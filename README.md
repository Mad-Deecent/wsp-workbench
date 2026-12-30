# wsp-workbench

[![CI](https://github.com/Mad-Deecent/wsp-workbench/actions/workflows/ci.yml/badge.svg)](https://github.com/Mad-Deecent/wsp-workbench/actions/workflows/ci.yml)
[![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg)](pyproject.toml)
[![License: MITNC-1.0](https://img.shields.io/badge/license-MITNC--1.0-green.svg)](LICENSE)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Mad-Deecent/wsp-workbench/blob/main/notebooks/01_colab_t4_quickstart.ipynb)

A hardware-agnostic, privately deployable platform for zero-training weight-space programming, collaborative agent teams, and adaptive optimization — minimizing the infrastructure required to get started without constraining the infrastructure available to scale.

`wsp-workbench` is a Python package (`>=3.12`) and CLI (`wsp`) that combines:

- **Zero-training weight-space Cartridges** compiled from compatible donor checkpoints onto one frozen Base Checkpoint.
- **Role-specialized Ensembles** served behind a separate multi-LoRA Cartridge Proxy with zero-drop hot swaps and canary-gated adaptation.
- **Sandboxed evolutionary runs and Swarms** that work with whatever task, container image, and evaluator you supply.

> **Status: Alpha.** Core Cartridge compilation, recipe/scorecard validation, multi-LoRA proxy serving with canary-gated swaps, and sandboxed evolutionary runs work today. Unifying a single top-level Swarm config across execution runners, adding resumable run ledgers for long evolutionary runs, and completing cross-domain benchmark scorecards are actively in progress.

## Who It Is For

- **Individual engineers and researchers** running local workstations who want stronger task-specific behavior from open-weight models without full fine-tuning.
- **Multi-GPU research teams and enterprises** operating privately controlled infrastructure with strict data governance requirements who want reproducible, auditable optimization at scale.
- **Teams with verifiable tasks** (numerical optimization, C/systems kernels, formal proofs, simulations) who already have — or can write — a script that scores candidate outputs inside a container.
- **Builders experimenting with weight-space methods** who want declarative YAML Recipes, published Scorecards, and honest comparisons against untouched base models and random controls.

## How It Works

```mermaid
flowchart LR
    Base["Base Checkpoint\n(frozen)"] --> Check["Compatibility Gate\n(wsp weights check)"]
    Donors["Compatible Donor\nCheckpoint(s)"] --> Check
    Check --> Compile["Streaming SVD Compiler\n(wsp weights build)"]
    Recipe["recipe.yaml\n(rank, ramps, weights)"] --> Compile
    Compile --> Cart["LoRA Cartridge(s)\n(PEFT / GGUF)"]
    Cart --> Proxy["Cartridge Proxy\n(wsp serve proxy)"]
    Proxy --> Ensemble["Ensemble / Swarm\n(role-bounded agents)"]
    Ensemble --> Sandbox["Isolated Sandbox\n+ Your Evaluator"]
    Sandbox -->|"score & feedback"| Ensemble
```

1. **Check and compile.** Verify architecture and spectral compatibility between a frozen Base Checkpoint and one or more post-trained donor checkpoints, then compile compact LoRA Cartridges from a declarative `recipe.yaml`.
2. **Compose and serve.** Group complementary specialist Roles into an Ensemble sharing one Base Checkpoint in VRAM, served through a decoupled Cartridge Proxy process (`wsp serve proxy`).
3. **Run in isolation.** Dispatch agents into a Sandbox backend (`docker` or cluster sandboxes for untrusted code; `local` strictly for trusted code only) with your Evaluator and optional canary-gated online adaptation.

## What It Does / What It Doesn't Do

**What it does:**
- Compiles deterministic PEFT LoRA, GGUF LoRA, or merged checkpoints from declarative YAML Recipes (CPU PyTorch works; no gradient training).
- Ships a lean core install free of `torch`, `numpy`, and orchestrator frameworks via explicit optional extras.
- Separates untrusted candidate execution (Sandbox), credential injection (Sandbox Auth Proxy), and adapter switching (Cartridge Proxy) into distinct boundaries.
- Tracks honest Scorecards (positive, negative, and null results) for bundled Recipes.

**What it doesn't do:**
- **Not a domain toolchain:** it does not bundle compilers, proof assistants, EDA tools, or data-lake connectors. Supply your own Sandbox image and Evaluator.
- **Not a hosted cluster manager:** GPU scheduling, node management, and model hosting live outside `wsp-workbench`. Pass any OpenAI-compatible or vLLM endpoint URL.
- **Not magic without feedback:** open-ended tasks can run standalone collaborative Swarms, but evolutionary search and online adaptation require a measurable Evaluator signal.

## Quickstart

### Try in Google Colab

| Notebook | What it covers | Launch |
| --- | --- | --- |
| [`01_colab_t4_quickstart.ipynb`](notebooks/01_colab_t4_quickstart.ipynb) | Zero-training Cartridge compilation and in-process hot-swap on a free T4 GPU | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Mad-Deecent/wsp-workbench/blob/main/notebooks/01_colab_t4_quickstart.ipynb) |
| [`02_custom_recipe_and_evolution.ipynb`](notebooks/02_custom_recipe_and_evolution.ipynb) | Author a custom `recipe.yaml`, spectrum-matched random control, and scaffolded workspace | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Mad-Deecent/wsp-workbench/blob/main/notebooks/02_custom_recipe_and_evolution.ipynb) |

### 1. Install

The core install stays fast and lightweight (no `torch`, `numpy`, or `openevolve`):

```bash
uv pip install -e .
# or: pip install -e .
```

Add only the extras you need:

| Extra | Adds | Needed for |
| --- | --- | --- |
| `[compile]` | `torch`, `numpy`, `safetensors` | Compatibility checks, SVD basis caching, Cartridge compilation |
| `[peft]` | `transformers`, `peft`, `accelerate` | Hugging Face / PEFT export workflows |
| `[drift]` | `numpy` | Telemetry drift outlier detection |
| `[evolve]` | `openevolve` | Evolutionary search (`wsp evolve`) |
| `[legion]` | `legion` | Legion spec validation & runs (`wsp swarm`) |
| `[mcp]` | `mcp` | Stdio MCP server integration |
| `[hub]` / `[s3]` | `huggingface_hub` / `boto3` | Publishing Cartridges to HF Hub or S3 |

### 2. Inspect and validate bundled Recipes (offline, no GPU required)

```bash
wsp weights list-recipes
```

Expected output:

```text
SLUG                                         RANK DONORS       GATE
--------------------------------------------------------------------
qwen2.5-1.5b/simplerl-band0-4                   4      1       PASS
qwen3-8b/gguk2on-math-r16                      16      1       PASS
qwen3-8b/nemotron-orch-r16                     16      1       PASS
r1-distill-qwen-1.5b/balanced-seed-r4           4      2     PRESET
r1-distill-qwen-1.5b/oe-tapered-safe-r16       16      3       PASS
```

Validate a Recipe and its published Scorecard gates:

```bash
wsp weights validate-recipe r1-distill-qwen-1.5b/oe-tapered-safe-r16 --require-scorecard-gates
```

Expected output:

```text
Schema OK: r1-distill-qwen-1.5b/oe-tapered-safe-r16 (sha256=49358e4dc99b, donors=3, max_rank=16)
Scorecard gates: PASS
```

### 3. Check compatibility, cache Donor Bases, and compile a Cartridge (requires `[compile]`)

For CPU-only compilation:

```bash
uv pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.2"
uv pip install -e ".[compile,peft,drift]"
```

Using the bundled `r1-distill-qwen-1.5b/oe-tapered-safe-r16` Recipe as an example, check compatibility, cache the top-k SVD Donor Bases under `./bases/<donor-name>`, and compile:

```bash
BASE=deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B

wsp weights check "$BASE" \
  nvidia/Nemotron-Research-Reasoning-Qwen-1.5B \
  nvidia/DLER-R1-1.5B-Research \
  agentica-org/DeepScaleR-1.5B-Preview

wsp weights cache-basis --base "$BASE" --donor nvidia/Nemotron-Research-Reasoning-Qwen-1.5B --out ./bases/nemotron
wsp weights cache-basis --base "$BASE" --donor nvidia/DLER-R1-1.5B-Research --out ./bases/dler
wsp weights cache-basis --base "$BASE" --donor agentica-org/DeepScaleR-1.5B-Preview --out ./bases/deepscaler

wsp weights build r1-distill-qwen-1.5b/oe-tapered-safe-r16 --bases-dir ./bases --out ./out/oe-r16
```

Use `--format gguf` or `--format merged` to target other local runtimes (default: `peft`).

### 4. Serve Cartridges behind the Cartridge Proxy

Create a minimal `routes.yaml`:

```yaml
base_model: deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B
backends:
  - http://127.0.0.1:8000/v1
routes:
  role/reasoning:
    path: ./out/oe-r16
```

Start the decoupled routing proxy in front of your vLLM server:

```bash
wsp serve proxy --config ./routes.yaml --cache-dir ./lora-cache
```

Data traffic listens on `127.0.0.1:8081` and the loopback admin API (`/admin/slots`, `/admin/swap`) listens on `127.0.0.1:8082` by default. Set a bearer token via `WSP_PROXY_ADMIN_TOKEN` (or `--admin-token <token>`) to authenticate admin routes, and optionally pass `--require-admin-token` to fail startup if no token is configured even on loopback.

### 5. Scaffold and run an evolutionary task (requires `[evolve]`)

```bash
uv pip install -e ".[evolve]"
wsp scaffold ./my-task --template evolve-quickstart
```

Expected output:

```text
Wrote ./my-task/initial_program.py
Wrote ./my-task/evaluator.py
Wrote ./my-task/config.yaml
```

Run against any OpenAI-compatible or vLLM endpoint (use `--sandbox docker` for untrusted candidate code; `--sandbox local` is strictly for trusted code only):

```bash
wsp evolve ./my-task/initial_program.py ./my-task/evaluator.py \
  -c ./my-task/config.yaml \
  --base-url http://localhost:8000/v1 \
  --model <your-model-id> \
  --sandbox docker
```

## Documentation & Further Reading

| Resource | What it covers |
| --- | --- |
| [`CHARTER.md`](CHARTER.md) | Product mission, requirements, non-goals, and falsification criteria |
| [`GLOSSARY.md`](GLOSSARY.md) | Canonical domain terminology (Base Checkpoint, Cartridge, Ensemble, Swarm, Sandbox) |
| [`docs/security-and-isolation.md`](docs/security-and-isolation.md) | Trust boundaries, proxy separation, and backend-specific evaluator isolation |
| [`docs/weight-space-programming.md`](docs/weight-space-programming.md) | Zero-training Cartridges, compatibility gating, streaming SVD, Recipes, and Scorecards |
| [`docs/swarms-and-ensembles.md`](docs/swarms-and-ensembles.md) | Declarative Swarms (`wsp-swarm/v1`), Ensembles (`wsp-ensemble/v1`), routing, and resumable Run Sessions |
| [`docs/evolution-and-adaptation.md`](docs/evolution-and-adaptation.md) | Candidate program evolution, Live Steward, Canary Gate, and falsification rules |
| [`recipes/SCHEMA.md`](recipes/SCHEMA.md) | Declarative `wsp-recipe/v1` specification and Scorecard gates |
| [`docs/adr/`](docs/adr/) | Architecture Decision Records (proxy boundaries, optional extras, ensemble manifests) |
| [`docs/benchmarks/`](docs/benchmarks/) | Recorded benchmark reports and JSON summaries |
| [`META_NOTES.md`](META_NOTES.md) | Candid experiment notes, methodology checks, and negative results |
| [`examples/`](examples/) & [`notebooks/`](notebooks/) | Starter configs and walkthrough notebooks |
| [`CONTRIBUTING.md`](CONTRIBUTING.md) | Local development setup, test suites, linting, and PR workflow |
| [`AGENTS.md`](AGENTS.md) | Conventions and guardrails for coding agents working in this repository |

## Getting Help & Contributing

- **Bugs and feature requests:** open an issue on [GitHub Issues](https://github.com/Mad-Deecent/wsp-workbench/issues).
- **Pull requests:** see [`CONTRIBUTING.md`](CONTRIBUTING.md) for setup, testing, and review expectations.

## License

Licensed under `MITNC-1.0` — see [`LICENSE`](LICENSE) for full terms. Third-party vendored skills under `.agents/skills/` (when present) retain their upstream MIT license and notice.
