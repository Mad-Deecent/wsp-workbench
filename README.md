# `wsp-workbench`

A single Python package (`wsp_workbench`, Python `>=3.12`) and CLI (`wsp`) for **zero-training weight-space LoRA cartridges**, **multi-LoRA serving with canary-gated swaps**, and **sandboxed evolutionary swarm orchestration**.

## In Plain English

- **Weight-Space Cartridges (`wsp weights`):** Compile compact, hot-swappable low-rank adapters (**Cartridges**) from open donor checkpoints onto a frozen **Base Checkpoint** using declarative YAML **Recipes** and published **Scorecards**.
- **Ensembles & Serving (`wsp serve`, `LiveRecipeSteward`):** Compose complementary specialist agents into role-bounded **Ensembles** served through a separate **Cartridge Proxy** process with zero-drop hot swaps, drift detection, and canary-gated adaptation.
- **Sandboxed Swarms & Evolution (`wsp evolve`, `wsp swarm`, `wsp scaffold`):** Dispatch **Swarms** (one or more **Ensembles**) or single-agent loops into isolating **Sandboxes** (`docker` or cluster sandboxes for untrusted code; `local` is trusted-code-only) with host-side secret injection, budget caps, and zero PyTorch dependency.
- **Developer Benchmarks & Evals (`experiments/`):** Versioned benchmark harnesses and fail-closed manifest hashing (`git_sha`, dirty flag, config hash, model revision, image digest, seed) kept separate from the everyday user CLI.

See [`CHARTER.md`](CHARTER.md) for product mission and boundaries, [`GLOSSARY.md`](GLOSSARY.md) for domain terminology, and [`docs/adr/`](docs/adr/) for architecture decision records (including optional-extra boundaries in [ADR-0004](docs/adr/0004-unified-single-package-optional-extras.md), separate proxy trust boundaries in [ADR-0002](docs/adr/0002-separate-proxy-trust-boundaries.md), and ensemble manifests / managed proxy lifecycles in [ADR-0005](docs/adr/0005-ensemble-manifest-and-managed-proxy-lifecycle.md)).

## Repository Layout

```text
wsp-workbench/
├── pyproject.toml                  # Single Hatchling wheel package with optional extras
├── CHARTER.md                      # Product charter, boundaries, and recurring check
├── GLOSSARY.md                     # Single bounded-context domain glossary
├── README.md                       # This overview
├── Dockerfile.sandbox              # Sandboxed coding-agent container image
├── compose.yaml                    # Optional local sandbox + proxy compose file
├── recipes/                        # Bundled YAML recipes & verified scorecards
├── notebooks/                      # Quickstart & custom recipe walkthrough notebooks
├── examples/                       # Starter configs (quickstart, Legion spec)
├── scripts/                        # Benchmark battery helpers
├── docs/
│   ├── adr/                        # Architecture Decision Records
│   ├── assets/                     # Architecture & benchmark SVG visuals
│   ├── benchmarks/                 # Recorded benchmark summaries
│   └── findings/                   # Structured experiment finding JSON records
├── src/wsp_workbench/
│   ├── __init__.py                 # Lightweight version metadata only
│   ├── cli.py                      # Thin Typer `wsp` CLI (lazy command imports)
│   ├── telemetry.py                # Shared stdlib-only W3C traceparent + OTLP/JSONL
│   ├── weights/                    # Schema, catalog, arch + optional [compile] core/exporters/scoring/publishers
│   ├── serving/                    # Cartridge ID, backends, admin client, Cartridge Proxy, Live Steward
│   ├── evolution/                  # Auth proxy, board, Legion, MCP, scaffold + optional [evolve] runner/generators/evaluators
│   └── runtime/sandboxes/          # Local, Docker, and Substrate sandbox primitives
├── experiments/                    # Versioned campaign harnesses & fail-closed manifest helper
└── tests/                          # weights/, serving/, evolution/, runtime/, integration/, boundary checks
```

## Quick Install

Core installs stay intentionally lightweight (zero `torch`, zero `numpy`, zero `openevolve`):

```bash
# Core CLI, recipe catalog, proxies, sandboxes, scaffolding (no torch/numpy/openevolve)
uv pip install -e .

# Add optional drift GMM outlier detection (NumPy only)
uv pip install -e ".[drift]"

# Add weight-space compilation (CPU PyTorch example)
uv pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.2"
uv pip install -e ".[compile,peft,drift]"

# Add evolutionary search runner (OpenEvolve, no PyTorch required)
uv pip install -e ".[evolve]"

# Add Legion spec runner / MCP server / publishers
uv pip install -e ".[legion,mcp,hub,s3]"
```

## Common CLI Commands

```bash
# Inspect and validate bundled recipes (works in core install, offline)
wsp weights list-recipes
wsp weights validate-recipe r1-distill-qwen-1.5b/oe-tapered-safe-r16 --require-scorecard-gates

# Build a LoRA cartridge (requires [compile])
wsp weights build r1-distill-qwen-1.5b/oe-tapered-safe-r16 --bases-dir ./bases --out ./out/oe-r16

# Run the decoupled Cartridge Proxy in front of vLLM
wsp serve proxy --config ./routes.yaml --cache-dir ./lora-cache

# Scaffold a starter project (quickstart, Legion, or recipe-based workspace)
wsp scaffold ./my-proj --template evolve-quickstart
wsp scaffold ./my-cartridge-proj --recipe r1-distill-qwen-1.5b/oe-tapered-safe-r16

# Run evolutionary search (requires [evolve])
wsp evolve ./my-proj/initial_program.py ./my-proj/evaluator.py -c ./my-proj/config.yaml

# Validate or run a Legion spec (requires [legion])
wsp swarm validate ./examples/legion-starter/spec.yaml
wsp swarm recommend "solve optimization tasks" --kind evolve

# Manage sandboxes & check parity
wsp sandbox gc --dry-run
wsp check-parity ./program.py ./evaluator.py --sandbox docker
```

## Testing

```bash
# Run core & unit test suites matching installed extras
pytest tests/test_core_wheel_boundaries.py tests/runtime/ tests/serving/test_cartridge_id.py tests/serving/test_admin_client.py
pytest tests/weights/ tests/serving/
pytest -m "not live" tests/evolution/ tests/runtime/
pytest tests/integration/ experiments/test_*.py
```

## Development & Review Check

> Read [`CHARTER.md`](CHARTER.md) at the start of development or review and after handoff or context loss. Identify the user outcome, applicable requirements (`FR-*` / `NFR-*`), and acceptance evidence. Revisit them at each consequential design decision, scope change, and milestone. Before closing, compare the delivered behavior with the charter and state what remains unverified. Resolve material conflicts with the owner; do not silently revise intent to fit code or tests.

## Field Notes & Recorded Results

See [`META_NOTES.md`](META_NOTES.md) for candid experiment notes, methodology checks, and negative results, and [`docs/benchmarks/`](docs/benchmarks/) for recorded JSON summaries.

## License

Licensed under `MITNC-1.0` (see [`LICENSE`](LICENSE)). Third-party vendored skills under `.agents/skills/` (when present) retain their upstream MIT license and notice.
