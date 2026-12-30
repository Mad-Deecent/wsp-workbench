# Collaborative Division-of-Labor Swarm Experiment (`lwe_structured_recovery`)

Experimental driver for **Test D** in `docs/EXPERIMENT_TRACKER.md`: comparing prompt-only
multi-turn **collaborative division of labor** across:

- `solo_1` — 1 multi-turn agent
- `ensemble_4` — 4-agent single Ensemble (`analyst`, `builder`, `solver`, `verifier`)
- `swarm_12` — 12-agent multi-Ensemble Swarm (3 specialist 4-agent Ensembles with
  dedicated squad channels plus a shared `#coord` channel)

on `FrontierCS/FrontierCS-2`'s `lwe_structured_recovery` benchmark (200 public
structured-LWE instances verified by exact mathematical predicates).

## Core Library Calls vs. Experimental Glue

**Reused core `wsp_workbench` primitives (no forks):**
- `wsp_workbench.serving.swarm.SwarmSpec` — declarative `wsp-swarm/v1` manifest loading and validation.
- `wsp_workbench.evolution.auth_proxy.HostLLMProxy` — host-side OpenAI proxy, per-route forwarding, and token usage accounting.
- `wsp_workbench.evolution.generators.pi_agent.{build_models_json,extension_files,parse_pi_jsonl_usage}` — Pi agent config, turn/timeout extensions, and JSONL usage parsing.
- `wsp_workbench.runtime.sandboxes.substrate.{SubstrateSandbox,sweep_substrate_actors}` — isolated gVisor CPU sandboxes and leak-free teardown.
- `wsp_workbench.runtime.sandboxes.base.write_file_command` — safe heredoc file injection into sandboxes.

**Experimental glue in this directory (stays in `hack/` until data earns graduation):**
- `task_bundle.py` — fetches, SHA-256-verifies, caches, and packs `lwe_structured_recovery` (`repo/` + `judge/`).
- `ledger_server.py` — thread-safe HTTP server exposing soft instance claims, live `Catalog.validate_secret()` witness submission into canonical atomic `solution.json`, a shared solver snippet store, and the pure-stdlib sandbox CLI `lwe-ledger`.
- `multi_channel_board.py` — wraps upstream `msgboard.local.ThreadedServer` with `#coord` plus one channel per Ensemble, per-agent tokens, and the pure-stdlib sandbox CLI `swarm-board`.
- `run_lwe_swarm.py` — orchestrates persistent concurrent Pi actors, records transcripts/solve curves/collaboration telemetry, and runs final parity grading with upstream `judge/evaluator.py`.
- `swarms/{solo_1,ensemble_4,swarm_12}.yaml` — prompt-only `wsp-swarm/v1` manifests.
- `test_driver.py` — offline unit tests including valid/invalid parity checks against upstream `judge/evaluator.py`.

## Environment Note

The standard Python sandbox image provides `python3`, `numpy`, `scipy`, `git`, `curl`, and
`tar` (without `gcc`/`fplll`). All arms share the exact same sandbox image, model, decoding
settings, context window, thinking mode, and wall-clock horizon. Raw run outputs belong under
`scratch/lwe_collab_swarm/` (never committed).
