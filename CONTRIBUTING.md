# Contributing to `wsp-workbench`

Thank you for contributing! This guide covers local setup, tests, code style, and how to propose changes that stay aligned with the project charter and package boundaries.

## Before You Start

Read these short documents first when changing behavior or domain boundaries:

- [`CHARTER.md`](CHARTER.md) — mission, functional/non-functional requirements, non-goals, and falsification criteria.
- [`GLOSSARY.md`](GLOSSARY.md) — canonical domain terminology (`Base Checkpoint`, `Cartridge`, `Recipe`, `Role`, `Ensemble`, `Swarm`, `Sandbox`, etc.).
- [`docs/adr/`](docs/adr/) — architecture decisions, especially:
  - [ADR-0002](docs/adr/0002-separate-proxy-trust-boundaries.md): separate proxy processes (`HostLLMProxy` vs. `CartridgeProxyServer`).
  - [ADR-0004](docs/adr/0004-unified-single-package-optional-extras.md): lean core wheel and optional extras.
  - [ADR-0005](docs/adr/0005-ensemble-manifest-and-managed-proxy-lifecycle.md): `wsp-ensemble/v1` manifests and managed proxy subprocesses.

## Prerequisites

- **Python `>=3.12`**
- **[`uv`](https://docs.astral.sh/uv/)** (recommended for reproducible installs and lockfile checks)
- **Docker** (optional, required only for isolated container sandbox tests)

## Local Development Setup

```bash
git clone https://github.com/Mad-Deecent/wsp-workbench.git
cd wsp-workbench
uv venv
source .venv/bin/activate

# Core + dev tooling (fast, no torch/numpy/openevolve)
uv pip install -e ".[dev]"
```

To install optional extras matching the CI environments:

```bash
# Weight-space compilation & drift tests (CPU PyTorch example)
uv pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.2"
uv pip install -e ".[compile,peft,drift,dev]"

# Evolutionary search runner tests (no PyTorch required)
uv pip install -e ".[evolve,dev]"

# Combined local environment matching the integration CI job
uv pip install -e ".[compile,peft,drift,evolve,dev]"
```

## Running Tests and Checks

CI runs four environments defined in [`.github/workflows/ci.yml`](.github/workflows/ci.yml). Run the checks that match the extras installed in your environment:

```bash
# 1. Core wheel boundaries & core unit tests (no torch/numpy/openevolve)
pytest -v \
  tests/test_core_wheel_boundaries.py \
  tests/runtime/ \
  tests/serving/test_cartridge_id.py \
  tests/serving/test_admin_client.py

# 2. Weights & serving tests (requires [compile,peft,drift])
pytest -v tests/weights/ tests/serving/

# 3. Offline evolution & runtime tests (requires [evolve])
pytest -m "not live" -v tests/evolution/ tests/runtime/

# 4. Integration & offline experiment harness tests (combined env)
pytest -v tests/integration/ experiments/test_*.py

# 5. Lockfile check & linter (required in CI)
uv lock --check
ruff check --select E,F,I --ignore E501 src tests experiments
```

Verify bundled recipe gates offline at any time:

```bash
wsp weights list-recipes
wsp weights validate-recipe r1-distill-qwen-1.5b/oe-tapered-safe-r16 --require-scorecard-gates
wsp weights validate-recipe qwen2.5-1.5b/simplerl-band0-4 --require-scorecard-gates
wsp weights validate-recipe r1-distill-qwen-1.5b/balanced-seed-r4
```

## Repository Layout

| Path | Responsibility |
| --- | --- |
| `src/wsp_workbench/cli.py` | Thin Typer `wsp` CLI with lazy imports for optional extras |
| `src/wsp_workbench/telemetry.py` | Stdlib-only W3C `traceparent` propagation + OTLP/JSONL export |
| `src/wsp_workbench/weights/` | Recipe/Scorecard schemas, catalog, architecture gates, optional `[compile]` core/exporters/publishers |
| `src/wsp_workbench/serving/` | Cartridge identity, vLLM/admin backends, Cartridge Proxy, Live Steward |
| `src/wsp_workbench/evolution/` | Auth proxy, Message Board, Legion/MCP/scaffold helpers, optional `[evolve]` runner/generators/evaluators |
| `src/wsp_workbench/runtime/sandboxes/` | Local, Docker, and pluggable cluster sandbox backends |
| `recipes/` | Bundled YAML Recipes and published Scorecards (`recipes/SCHEMA.md`) |
| `examples/` & `notebooks/` | Starter task configs and walkthrough notebooks |
| `experiments/` | Versioned developer benchmark harnesses and fail-closed manifest helpers |
| `docs/adr/`, `docs/benchmarks/`, `docs/findings/` | Architecture decisions, benchmark summaries, and structured experiment records |
| `tests/` | Unit, integration, and wheel-boundary test suites |

## Contribution Guidelines

1. **Propose larger changes first:** for new features, schema changes, or architectural shifts, open an issue describing the user outcome and link the relevant `FR-*`/`NFR-*` items from `CHARTER.md` before writing lots of code.
2. **Keep PRs focused and small:** include targeted tests and update relevant docs (`README.md`, `GLOSSARY.md`, `recipes/SCHEMA.md`, or a new ADR under `docs/adr/`) in the same PR.
3. **Preserve optional-extra boundaries ([ADR-0004](docs/adr/0004-unified-single-package-optional-extras.md)):** do not introduce top-level imports of `torch`, `numpy`, `openevolve`, `legion`, or `mcp` in core modules or `cli.py`.
4. **Separate user workflows from developer benchmarks:** everyday execution belongs in `src/wsp_workbench/` (`wsp`); A/B comparisons, placebo controls, and statistical harnesses belong in `experiments/` and must call the real `wsp` primitives rather than bypassing them.
5. **Security & privacy hygiene:** never commit secrets, API tokens, credentials, local absolute paths, private hostnames, or internal infrastructure names. Keep unverified model/adapter experiments private until they pass evaluation gates.
6. **Honest reporting:** retain positive, negative, and null benchmark results in `docs/benchmarks/`, `docs/findings/`, or `META_NOTES.md`; do not bury or silently drop failed runs.

## Style & Commits

- Python `>=3.12`, formatted and linted with `ruff` (`line-length = 100`, rules `E,F,I`, `E501` ignored in CI).
- Use concise imperative commit messages (for example, `feat: ...`, `fix: ...`, `docs: ...`, `refactor: ...`, `test: ...`).
- Open PRs against `main` and ensure all four CI jobs pass before merging.
