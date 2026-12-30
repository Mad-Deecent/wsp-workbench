# Keep the Cartridge Proxy and Sandbox Auth Proxy Separate

Even after unifying into a single `wsp_workbench` package, `wsp_workbench.serving.proxy.CartridgeProxyServer` (**Cartridge Proxy**) and `wsp_workbench.evolution.auth_proxy.HostLLMProxy` (**Sandbox Auth Proxy**) remain separate processes with distinct interfaces and trust boundaries. The **Sandbox Auth Proxy** sits between untrusted sandboxed agents and upstream APIs to inject secrets and enforce budget accounting, whereas the **Cartridge Proxy** sits directly in front of a vLLM GPU server to manage LoRA slot pools, serialize zero-drop hot swaps, and validate local cartridge directories. Merging them would widen the blast radius of a sandbox compromise onto administrative swap endpoints and couple secret injection to GPU serving lifecycles.

## Consequences

- Both proxies share the single stdlib-only `wsp_workbench.telemetry` module (no PyTorch, no `openevolve`), while keeping separate process identities (`service_name`), configs, queues, and lifecycles.
- Cross-proxy observability relies strictly on the W3C `traceparent` wire contract and aligned OpenTelemetry / JSONL field names, enforced by `tests/integration/test_telemetry_contract.py` (two-process propagation, invalid-header rejection, OTLP attribute/array encoding parity, JSONL type preservation, stalled-collector isolation, credential redaction, and `/admin/swap` auth isolation).
