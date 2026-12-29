# `wsp-workbench`

Unified workspace for **zero-training weight-space LoRA cartridges** (`packages/wsp-evolve`), **sandboxed evolutionary swarm orchestration** (`packages/evoswarm`), and **versioned, reproducible experiments** (`experiments/`).

## In Plain English

- **`packages/wsp-evolve` (`wsp` CLI):** Compiles, validates, hot-swaps, and canary-gates lightweight LoRA "cartridges" from donor checkpoints on top of a frozen base model (PyTorch CPU/GPU, Python `>=3.11`).
- **`packages/evoswarm` (`evoswarm` CLI):** Runs isolated, verifier-guided evolutionary search loops over programs and multi-agent specs using OpenEvolve, Pi, Legion, and sandboxed containers — **zero PyTorch dependency** (Python `>=3.12`).
- **`experiments/`:** Versioned experimental drivers, shared helpers, and campaign manifest hashing (`git_sha`, dirty flag, config hash, model revision, image digest, seed) that compose both packages transparently.
- **`tests/integration/`:** Cross-package contract tests (scaffolding execution, W3C `traceparent` wire interoperability).
- **[`META_NOTES.md`](META_NOTES.md):** Candid field notes covering Wave 1 methodology drift, bugs caught in adversarial review, negative results, and Wave 2 guardrails.

> Both packages remain **independently wheel-installable** with unchanged import names (`wsp_evolve`, `evoswarm`) and CLIs (`wsp`, `evoswarm`).

## Repository Layout

```text
wsp-workbench/
├── pyproject.toml                  # uv workspace root (two independent packages)
├── README.md                       # This overview
├── META_NOTES.md                   # Single canonical field-notes & Wave 1 validity log
├── MIGRATION.md                    # Frozen Wave 1 repo SHAs & lockfile hashes
├── .github/workflows/
│   ├── ci.yml                      # 3 independent jobs (wsp-evolve 3.11/3.12, evoswarm no-torch, integration)
│   └── sandbox-image.yml           # Builds ghcr.io/mad-deecent/evoswarm-sandbox
├── packages/
│   ├── wsp-evolve/                 # Cartridge compiler, recipes, hot-swap proxy, live steward
│   └── evoswarm/                   # OpenEvolve/Legion orchestration, evaluators, sandboxes, auth proxy
├── experiments/                    # Versioned campaign harnesses & manifest helper
└── tests/integration/              # Cross-package contract tests
```

## Quick Install

```bash
# Install wsp-evolve standalone (CPU PyTorch)
uv pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.2"
uv pip install -e "packages/wsp-evolve[dev]"

# Install evoswarm standalone (no PyTorch required)
uv pip install -e "packages/evoswarm[dev]"

# Full workspace tests (root integration + experiments)
pytest tests/integration experiments/
```

## Wave 1 Summary (Frozen Snapshots)

See [`MIGRATION.md`](MIGRATION.md) for the immutable Wave 1 repository SHAs (`Mad-Deecent/wsp-evolve` and `Mad-Deecent/evoswarm`, tagged `wave1-frozen`) and [`META_NOTES.md`](META_NOTES.md) for the full exceptions and threats-to-validity audit log.

- **Verified `Qwen/Qwen3-8B` cartridges** ([Hugging Face collection](https://huggingface.co/collections/btdeviant/wsp-evolve-cartridges)): `gguk2on-math-r16` (coding/math) and `nemotron-orch-r16` (tool calling & safe abstention).
- **Verified `binary_fuse_filter` C99 search (35B MoE):** `40.42 → 43.90` median (`+3.48`, `3/3` interleaved `train` pairs; `final` split stayed locked).
- **Frozen `M4.2` (`circle_packing`, `N=6`, aligned vs. non-B placebo):** Inconclusive (`4/6` B wins, `mean +0.054`, `exact_p = 0.500`; order difference `PB − BP = +0.219`). Separate `M4.2b` (`N=4`): inconclusive (`2/4`, `exact_p = 0.875`). Exploratory `+300s` mechanism signal: canary-accepted swaps beat rejected swaps in both arms (`B: +0.073 vs +0.011`, `P: +0.046 vs +0.004`).
- **Terse "Caveman" CoT A/B (`N=3`, un-rerolled `SV/SV/SV`):** `−55%` to `−59%` median completion tokens and `2.2–2.5×` faster calls, with `+4.8 pp` truncations and mixed peak score (`1/3` win, `mean −0.044`).

## License

Parent workspace code is licensed under `MITNC-1.0` (see [`LICENSE`](LICENSE)). Third-party vendored skills under `.agents/skills/` (when present) retain their upstream MIT license and notice.
