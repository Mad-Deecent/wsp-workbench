# Glossary Map

`wsp-workbench` spans three bounded contexts that communicate strictly through explicit wire contracts, versioned manifests, and exported artifacts rather than shared mutable state.

## Contexts

- [Weight-Space Compilation & Serving (`wsp-evolve`)](./packages/wsp-evolve/GLOSSARY.md): compiles zero-training weight-space **Cartridges** from open checkpoints, validates them against **Scorecard** gates, and hot-swaps them behind the **Cartridge Proxy** with canary-gated **Live Steward** control.
- [Evolutionary Swarms (`evoswarm`)](./packages/evoswarm/GLOSSARY.md): orchestrates sandboxed coding-agent **Swarms** and **Parallel Worker Loops**, enforces token budgets through the **Sandbox Auth Proxy**, and scores **Candidate Programs** inside isolated **Evaluators**.
- [Experimental Campaigns (`experiments`)](./experiments/GLOSSARY.md): drives controlled, preregistered **Campaigns** comparing arms under **Trigger Parity** and **Grader Parity** with fail-closed **Campaign Manifests** enforced via `CampaignSession` on Wave 2+ runners (legacy Wave 1 `m3_harness.py` remains grandfathered).

## Relationships

- **`wsp-evolve` → `evoswarm`**: `wsp-evolve` exports runnable **Cartridges** (served over OpenAI-compatible HTTP) and scaffolds starter projects consumed by `evoswarm`. `evoswarm` remains free of PyTorch and weight-space dependencies.
- **`evoswarm` ↔ `wsp-evolve` (Wire Contract)**: Requests crossing from the **Sandbox Auth Proxy** to the **Cartridge Proxy** propagate W3C `traceparent` headers and emit matching OpenTelemetry (`arrayValue` included) and JSONL event payloads, verified by `tests/integration/test_telemetry_contract.py`. See `docs/adr/0002-separate-proxy-trust-boundaries.md` and `docs/architecture/CODEBASE_AUDIT.md`.
- **`experiments` → `wsp-evolve` & `evoswarm`**: **Campaign** harnesses treat both packages as versioned dependencies invoked through their public interfaces; Wave 2+ runners target fail-closed **Campaign Manifest** enforcement recording code revision, configuration hash, model revision, and runtime image digest.
- **Shared Term Disambiguation**: Do not use bare *adapter*, *proxy*, *steward*, or *swarm* across contexts. Always qualify the concept (**Cartridge Proxy** vs. **Sandbox Auth Proxy**; **Cartridge** vs. **Donor Basis**; **Swarm** vs. **Parallel Worker Loop**).
