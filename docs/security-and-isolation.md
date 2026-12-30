# Trust Boundaries, Sandbox Isolation & Anti-Gaming

`wsp-workbench` separates **who generates code**, **who holds credentials**, **who switches model adapters**, and **who scores candidate outputs**. Each boundary runs with minimal privileges to reduce blast radius: agents do not receive host API keys, the host's evaluator files stay outside agent workspaces, and frozen roles reject admin weight swaps.

## Architecture Overview

```mermaid
flowchart LR
    subgraph AgentZone["Agent Execution (Untrusted)"]
        Agent["Agent Sandbox\n(apiKey: EMPTY)"]
    end

    subgraph HostZone["Host Trust Boundaries (Separate Processes)"]
        Auth["Sandbox Auth Proxy\nHostLLMProxy\n• injects upstream key\n• enforces token budget"]
        Cart["Cartridge Proxy\nwsp serve proxy\n• manages LoRA slots\n• loopback admin API"]
    end

    subgraph ServingZone["Model Backend"]
        LLM["vLLM / OpenAI-compatible\nInference Server"]
    end

    subgraph EvalZone["Ephemeral Evaluator Boundary"]
        Runner["Host Runner"] -->|"fresh copy of\nevaluator + candidate"| EvalSB["Ephemeral Evaluator Sandbox\n(docker: network=none, python -I -B)"]
        EvalSB -->|"structured score"| Runner
    end

    Agent -->|"HTTP (no secrets)"| Auth
    Auth -->|"HTTP + W3C traceparent"| Cart
    Cart -->|"HTTP + active Cartridge"| LLM
    Cart -.->|"admin API (loopback + token)"| Steward["Live Steward /\nAdmin Client"]
```

## Two Separate Proxy Processes

Per [ADR-0002](adr/0002-separate-proxy-trust-boundaries.md) and [ADR-0005](adr/0005-ensemble-manifest-and-managed-proxy-lifecycle.md), the **Sandbox Auth Proxy** and the **Cartridge Proxy** always run in separate OS processes with distinct configs, lifecycles, and credentials:

- **Sandbox Auth Proxy (`src/wsp_workbench/evolution/auth_proxy.py`, `HostLLMProxy`):**
  - Sits directly between sandboxed agents and upstream LLM endpoints.
  - Agents receive `apiKey: EMPTY`; `HostLLMProxy` injects `Authorization: Bearer <key>` strictly on the host side.
  - Enforces optional token-budget admission control (`max_tokens_budget`) by estimating prompt tokens (~3 chars/token), reserving estimated prompt plus clamped completion tokens (`_reserve_tokens`), and releasing reservations before completing each response (including streaming SSE and error paths). For HTTP `2xx` responses missing provider `usage`, `_finalize_usage()` falls back to an estimated token count; non-`2xx` error responses can release reservations without recording usage. Because admission relies on estimates, undercounting real prompt tokens can overshoot `max_tokens_budget` rather than enforcing a strict mathematical ceiling.
  - Never exposes LoRA swap or admin endpoints.

- **Cartridge Proxy (`src/wsp_workbench/serving/proxy.py`, `CartridgeProxyServer` via `wsp serve proxy`):**
  - Sits directly in front of the model backend to manage LoRA slot capacity, validate local cartridge directories, and serialize zero-drop swaps.
  - Exposes data traffic on `127.0.0.1:8081` and administrative endpoints (`/admin/slots`, `/admin/swap`) on a separate loopback listener (`127.0.0.1:8082` by default).
  - When managed by a runner subprocess, binds both listeners to ephemeral loopback ports, requires a fresh per-run bearer token passed via environment variable (`WSP_PROXY_ADMIN_TOKEN`, never via argv or sandbox config), exposes a readiness handshake, and monitors its parent PID so abrupt parent termination cannot leave orphan proxies behind.
  - Refuses non-loopback admin binds unless explicitly allowed inside an isolated network with a non-empty bearer token.

- **Cross-proxy telemetry:** Both processes share the stdlib-only `wsp_workbench.telemetry` module and correlate spans strictly via W3C `traceparent` headers with credential redaction.

## Evaluator Isolation & Backend-Specific Guarantees

When you run with an isolating evaluator backend (`--eval-sandbox docker` or `substrate`, or `--sandbox docker` / `substrate` with default `--eval-sandbox auto`), candidate generation and candidate grading are decoupled in `src/wsp_workbench/evolution/evaluators/sandboxed.py`:

> **Important default:** `wsp evolve` defaults to `--sandbox local --eval-sandbox auto`, which resolves to evaluator backend `none` (`resolve_eval_sandbox` in `src/wsp_workbench/evolution/runner.py`). Agent execution (`--sandbox`) and candidate grading (`--eval-sandbox`) are configured independently: for untrusted agent execution, pass an isolating `--sandbox` (`docker` or `substrate`); for isolated grading, keep `--eval-sandbox auto` or explicitly set `--eval-sandbox docker` / `substrate`.

1. **Host evaluator integrity during isolated grading:** When grading runs on `docker` or `substrate`, every evaluation copies the host's pristine `evaluator.py`, the candidate file, and a minimal `_runner.py` into a fresh environment so grading cannot overwrite the host's evaluator script or mutate host test fixtures between iterations. (When `--sandbox local` is used for agent execution, agent processes themselves still run directly on the host.)
2. **Fresh isolated subprocess (`python -I -B`):** Candidates are evaluated in isolated Python mode (`-I`, ignoring user site/environment paths and preventing script-dir shadowing) with bytecode disabled (`-B`), rather than imported into the host runner process where `sys.modules` caching could mask failures.
3. **Backend-specific guarantees:**
   - **`docker` (recommended for untrusted code):** Launches a fresh ephemeral `DockerSandbox` per candidate with `--rm`, `--network none` (zero egress), `--memory 2g`, `--cpus 2`, and a strict timeout, parses structured output (`EVOSWARM_EVAL:` payload), and stops/removes the container in a `finally:` block. Note that while the **host** `evaluator.py` is untouched, the **per-run container copy** at `/workspace/evaluator.py` is writable during that single candidate's execution (it is not mounted read-only).
   - **`substrate` (cluster sandbox backend):** Dispatches the evaluator and candidate into a cluster actor using a fresh temporary directory and an inner `python -I -B` subprocess timeout. `sandboxed.py` itself does not enforce network isolation for `substrate`; egress policy depends on the external cluster sandbox configuration.
   - **`local` / `eval_sandbox=none` (trusted code only):** Provides **no filesystem or network isolation**. Reserve strictly for trusted code and local development; never use for untrusted candidate execution.

### What Isolation Does — and Does Not — Guarantee

> **Important:** Guarantees are strictly scoped to **host evaluator integrity** and the active backend's controls: `docker` disables network access (`--network none`) and removes the container after each run, though its per-run `/workspace/evaluator.py` copy is writable during execution; `substrate` provides a fresh temporary directory and subprocess timeout inside the actor (network policy is governed externally); `local` / `eval_sandbox=none` provides neither filesystem nor network isolation. None of these compensate for a weak evaluator.

Domain soundness still depends on writing an evaluator that verifies hard constraints, checks numerical validity (for example, rejecting `NaN`/`Inf` or degenerate outputs), and tests held-out or randomized cases where applicable.

Before trusting a remote sandbox backend for evaluation, verify that it agrees with your local reference grader on both valid and invalid fixtures:

```bash
wsp check-parity ./program.py ./evaluator.py --sandbox docker
```

`wsp check-parity` checks score agreement within `--tol` (default `1e-9`) and helps catch missing container dependencies, path differences, or silently swallowed errors before committing compute.

## Static Swap Locks & Provenance Hygiene

- **Frozen role protection:** Roles marked frozen reject live weight-swap requests with `RouteFrozenError` inside both `CartridgeProxyServer` and `LiveRecipeSteward`. Static benchmark arms cannot invoke live swaps.
- **Fail-closed experiment provenance (`experiments/`):** Developer benchmark runs freeze `git_sha`, `dirty` status, `config_sha256`, `model_revision`, `image_digest`, and `seed` into immutable manifests. Trace assertions confirm which exact model or Cartridge served each request, and completed zero-valid-candidate runs are recorded distinctly from infrastructure failures rather than discarded.

## Related Documents

- [`CHARTER.md`](../CHARTER.md) — non-functional safety requirement `NFR-03` and user/benchmark separation (`FR-05`).
- [ADR-0002](adr/0002-separate-proxy-trust-boundaries.md) — separate proxy trust boundaries.
- [ADR-0005](adr/0005-ensemble-manifest-and-managed-proxy-lifecycle.md) — ensemble manifests and managed proxy subprocess lifecycle.
- [`docs/evolution-and-adaptation.md`](evolution-and-adaptation.md) — how isolated evaluators feed both evolutionary search and online Canary Gates.
