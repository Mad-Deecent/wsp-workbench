# Keep the Cartridge Proxy and Sandbox Auth Proxy Separate

Even after consolidating both packages into one monorepo, `wsp_evolve.proxy.CartridgeProxyServer` (**Cartridge Proxy**) and `evoswarm.proxy.HostLLMProxy` (**Sandbox Auth Proxy**) remain separate processes with distinct interfaces and trust boundaries. The **Sandbox Auth Proxy** sits between untrusted sandboxed agents and upstream APIs to inject secrets and enforce budget accounting, whereas the **Cartridge Proxy** sits directly in front of a vLLM GPU server to manage LoRA slot pools, serialize zero-drop hot swaps, and validate local cartridge directories. Merging them would widen the blast radius of a sandbox compromise onto administrative swap endpoints and couple secret injection to PyTorch/GPU serving lifecycles.

## Consequences

- Cross-proxy observability relies strictly on the W3C `traceparent` wire contract and aligned OpenTelemetry / JSONL field names. `tests/integration/test_telemetry_contract.py` currently verifies `traceparent` header interoperability and invalid-header rejection only; OTLP and JSONL field-encoding parity remains a planned contract-fixture addition.
- Any future shared telemetry helper must remain zero-dependency stdlib Python (no PyTorch, no `openevolve`) so both proxies stay independently deployable.
