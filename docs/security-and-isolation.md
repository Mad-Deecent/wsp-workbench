# Trust Boundaries, Sandbox Isolation & Anti-Gaming

`wsp-workbench` separates **who generates code**, **who holds credentials**, **who switches model adapters**, and **who scores candidate outputs**. Each boundary runs with minimal privileges so a buggy or adversarial candidate cannot leak API keys, modify its own evaluator, or swap weights on frozen roles.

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
        Runner["Host Runner"] -->|"fresh copy of\nevaluator + candidate"| EvalSB["Zero-Egress Sandbox\n(network=none, python -I -B)"]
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
  - Enforces optional hard token allowances (`max_tokens_budget`) using pre-request reservation and reconciles usage before completing each response (including streaming SSE responses and error paths).
  - Never exposes LoRA swap or admin endpoints.

- **Cartridge Proxy (`src/wsp_workbench/serving/proxy.py`, `CartridgeProxyServer` via `wsp serve proxy`):**
  - Sits directly in front of the model backend to manage LoRA slot capacity, validate local cartridge directories, and serialize zero-drop swaps.
  - Exposes data traffic on `127.0.0.1:8081` and administrative endpoints (`/admin/slots`, `/admin/swap`) on a separate loopback listener (`127.0.0.1:8082` by default).
  - When managed by a runner subprocess, binds both listeners to ephemeral loopback ports, requires a fresh per-run bearer token passed via environment variable (`WSP_PROXY_ADMIN_TOKEN`, never via argv or sandbox config), exposes a readiness handshake, and monitors its parent PID so abrupt parent termination cannot leave orphan proxies behind.
  - Refuses non-loopback admin binds unless explicitly allowed inside an isolated network with a non-empty bearer token.

- **Cross-proxy telemetry:** Both processes share the stdlib-only `wsp_workbench.telemetry` module and correlate spans strictly via W3C `traceparent` headers with credential redaction.

## Why Agents Cannot Modify or Game Their Own Tests

Candidate generation and candidate grading are strictly decoupled in `src/wsp_workbench/evolution/evaluators/sandboxed.py`:

1. **Candidate execution never owns the host evaluator:** Every evaluation copies the host's pristine `evaluator.py`, the candidate file, and a minimal `_runner.py` into a fresh isolated environment. Nothing the agent wrote in its working directory can overwrite the host evaluator script or mutate test fixtures between iterations.
2. **Fresh isolated subprocess (`python -I -B`):** Candidates are evaluated inside a clean temporary directory in isolated Python mode (`-I`, ignoring user site/environment paths and preventing script-dir shadowing) with bytecode disabled (`-B`), rather than imported into the host runner process where `sys.modules` caching could mask failures.
3. **Ephemeral sandbox backends:**
   - **`docker` (recommended for untrusted code):** Launches a fresh ephemeral `DockerSandbox` per candidate with `--rm`, `--network none` (zero egress), `--memory 2g`, `--cpus 2`, and a strict timeout, parses structured output (`EVOSWARM_EVAL:` payload), and stops/removes the container in a `finally:` block.
   - **`substrate` (cluster sandbox backend):** Dispatches the evaluator and candidate into an isolated cluster actor using a fresh temporary directory and an inner `python -I -B` subprocess timeout.
   - **`local` (trusted code only):** Provides **no filesystem or network isolation**. Reserve `local` strictly for trusted code and local development; never use it for untrusted candidate execution.

### What Isolation Does — and Does Not — Guarantee

> **Important:** Sandbox isolation prevents agents from editing the evaluator file on disk, calling external networks during grading, or leaking mutable state across candidates. It **does not** compensate for a weak evaluator.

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
