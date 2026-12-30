# Separate `wsp-ensemble/v1` Squad Manifests and Managed Proxy Subprocesses

`wsp-workbench` separates declarative **Ensemble** manifests (`wsp-ensemble/v1`) from both single-**Cartridge** **Recipes** (`wsp-recipe/v1`) and upstream execution-runner configs (such as OpenEvolve `config.yaml` and Legion `spec.yaml`). An **Ensemble** defines a squad of complementary agents — their **Roles**, `use_for`/`avoid_for` contracts, delegation targets, budget shares, pinned **Cartridge** references, and frozen-vs-mutable adaptation rules — on one frozen **Base Checkpoint**. Execution strategies own how those **Roles** run: OpenEvolve selects and validates its `synthesizer` role in run configuration, while Legion preserves peer-only collaboration, keeping runner-specific fields out of `wsp-ensemble/v1`.

When a runner manages a local **Cartridge Proxy** on the user's behalf, it spawns `wsp serve proxy` as a separate child subprocess rather than running `CartridgeProxyServer` in-process alongside `HostLLMProxy`. This preserves the separate process identities, configs, queues, and trust boundaries required by [ADR-0002](0002-separate-proxy-trust-boundaries.md).

## Considered Options

- **Embed `synthesizer` inside `wsp-ensemble/v1`:** rejected because synthesis is an OpenEvolve execution-strategy concern that leaks into runner-agnostic squad definitions and has no meaning for peer-only **Swarms**.
- **Reuse `wsp-recipe/v1` for multi-agent squads:** rejected because a **Recipe** compiles one **Cartridge**, whereas an **Ensemble** composes multiple agents and their role/delegation/adaptation contracts on a shared **Base Checkpoint**.
- **Run `CartridgeProxyServer` in-process inside `run_evolve`:** rejected because sharing a process and `TelemetryExporter` with `HostLLMProxy` violates [ADR-0002](0002-separate-proxy-trust-boundaries.md) and widens blast radius onto administrative swap endpoints.

## Consequences

- Managed `wsp serve proxy` subprocesses bind both data and admin listeners strictly to loopback on child-bound ephemeral ports, require a fresh per-run admin token passed only through the child environment (never argv or sandbox config), expose a bounded readiness handshake verifying both listeners and expected routes, and run parent-death detection so abrupt parent termination cannot leave orphan proxies behind.
- Runners never terminate an externally managed **Cartridge Proxy**, and `HostLLMProxy` never exposes admin routes or admin credentials to **Sandboxes**.
- Traffic flows strictly as **Sandbox** → **Sandbox Auth Proxy** (`HostLLMProxy`) → **Cartridge Proxy** (`wsp serve proxy`) → model backend, connected over HTTP with W3C `traceparent` continuity.
- Detailed field definitions remain in the versioned schema specification rather than this ADR.
