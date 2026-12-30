# Unify into a Single `wsp_workbench` Package with Optional Extras

We replaced the two-package `uv` workspace with a single Hatchling Python package (`wsp-workbench`, Python `>=3.12`) exposing one `wsp` CLI, one stdlib-only `wsp_workbench.telemetry` module, and strictly enforced optional dependency extras. Keeping two separate packages duplicated W3C `traceparent` / OTLP telemetry code, fragmented tests and docs, and forced cross-package wiring across every scaffold and campaign runner. This decision supersedes [ADR-0001](0001-uv-workspace-monorepo.md).

## Optional Dependency Boundaries

- **Core (zero `torch`, zero `numpy`, zero `openevolve`):** `httpx`, `pydantic`, `pyyaml`, `typer`. Covers `wsp_workbench.telemetry`, `weights.{schema,catalog,arch}`, `serving.{cartridge_id,backends,admin_client,proxy,steward}` (EWMA/Page-Hinkley drift detection), `evolution.{auth_proxy,board,legion,mcp,scaffold}`, and `runtime.sandboxes`.
- **`[drift]`:** `numpy>=1.26` (gates `GMMOutlierDetector` cleanly with an actionable `ImportError`).
- **`[compile]`:** `torch>=2.2`, `numpy>=1.26`, `safetensors>=0.4` (gates `weights.{core,exporters,scoring,publishers}` and on-the-fly compilation in `CartridgeProxyServer` and `LiveRecipeSteward`).
- **`[peft]`:** `transformers`, `peft`, `accelerate` (local HF/PEFT inference backend).
- **`[evolve]`:** pinned `openevolve` commit (gates `evolution.runner`, `evolution.generators`, and `evolution.evaluators`).
- **`[legion]`:** pinned `legion` commit (Legion spec validation/runner and Msgboard).
- **`[mcp]`**, **`[hub]`**, **`[s3]`**, **`[dev]`**: focused opt-in integrations.

## Considered Options

- **Keep two workspace packages (`wsp-evolve` + `evoswarm`):** rejected because duplicate telemetry helpers, dual CLIs, and split glossaries/audits added maintenance friction without providing stronger runtime isolation than optional extras verified in fresh wheels.
- **Unify with eager heavy dependencies:** rejected because sandboxed hosts, CI runners, and proxy containers must stay free of PyTorch, NumPy, and OpenEvolve unless explicitly requested.

## Consequences

- Separate process trust boundaries remain enforced per [ADR-0002](0002-separate-proxy-trust-boundaries.md): `CartridgeProxyServer` and `HostLLMProxy` still run as distinct processes with separate `service_name`s, queues, and lifecycles while sharing `wsp_workbench.telemetry`.
- CI enforces four fresh non-editable wheel gates on Python 3.12: `core-wheel` (asserting `torch`, `numpy`, and `openevolve` are absent, tested from `/tmp` outside the checkout), `compile-wheel`, `evolve-wheel` (asserting `torch` is absent), and `combined-and-experiments`.
- Legacy package compatibility shims are intentionally omitted; cutover is clean and atomic.
