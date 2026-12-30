# Weight-Space Programming: Cartridges, Recipes & Scorecards

`wsp-workbench` adapts small local language models **without gradient training**. Instead of fine-tuning and duplicating full model weights for each task, it extracts compact low-rank behavioral **Cartridges** from existing post-trained **Donor Checkpoints** relative to one shared frozen **Base Checkpoint**, then serves multiple specialist Cartridges on top of that single base model in VRAM.

## Core Idea

Given a frozen **Base Checkpoint** $W_{\text{base}}$ and a compatible post-trained **Donor Checkpoint** $W_{\text{donor}}$:

$$\Delta W = W_{\text{donor}} - W_{\text{base}}$$

If the donor shares the base checkpoint's architecture and embedding interface, most of the behavioral shift lives in a concentrated low-rank subspace of the projection matrices. A **Recipe** describes how to weight, shape across layers, and truncate those deltas into a compact LoRA **Cartridge** that can be hot-swapped onto $W_{\text{base}}$ at inference time.

## End-to-End Pipeline

```mermaid
flowchart LR
    Base["Base Checkpoint\n(frozen)"] --> Gate["1. Compatibility Gate\nwsp weights check"]
    Donors["Donor Checkpoint(s)"] --> Gate
    Gate -->|"GREEN / YELLOW"| Basis["2. Streaming SVD Cache\nwsp weights cache-basis"]
    Basis -->|"svd_basis.safetensors"| Build["3. Recipe Compiler\nwsp weights build"]
    Recipe["recipe.yaml\n(wsp-recipe/v1)"] --> Build
    Build --> Out["Cartridge\n(PEFT / GGUF / merged)"]
    Out --> GateSC["4. Scorecard Gates\nwsp weights validate-recipe"]
```

### 1. Compatibility Gate (`wsp weights check`)

Before caching or compiling, `src/wsp_workbench/weights/core.py` streams layer pairs to verify compatibility without loading entire models into GPU memory:

- **Architecture Family & Model Type:** Checks both the layout contract (`Architecture Family`, e.g., `qwen2`, `llama`, `gemma2`, `phi3`) and exact upstream `model_type` independently alongside tensor parity and critical config mismatches.
- **Interface & spectral metrics:** Measures relative Frobenius delta (`rel_fro`), embedding and `lm_head` shift (`embed`, `lm_head`), stable rank, and top-16 singular energy.
- **Verdicts:**
  - **`GREEN`:** Compatible tensor/config ABI and concentrated spectrum suitable for low-rank Cartridge extraction.
  - **`YELLOW`:** Moderate interface shift (`embed` or `lm_head` ≥ 1%) or higher spectral spread (`mean_stable_rank` ≥ 35); test higher rank and guardrails.
  - **`RED` (exit code `2`):** Tensor parity or critical config mismatch, substantial interface shift (`embed` or `lm_head` ≥ 5%), or broad spectral spread (`mean_stable_rank` ≥ 100, typical of distillation or full retraining).

It also flags precision risks — when `0 < mean_rel_fro < 0.2%` (below `bf16` ULP, ~0.78%), unmerged LoRA or `fp32`/`fp16` merges are recommended instead of naive `bf16` merging.

### 2. Streaming SVD Donor Bases (`wsp weights cache-basis`)

Caching computes the top-$k$ singular triplets of $\Delta W$ per projection matrix in streaming fashion and writes `svd_basis.safetensors` under `./bases/<donor-name>` (default `--rank 64`). Because Donor Bases are reusable, you can iterate on dozens of Recipe variations on CPU in seconds without recomputing SVDs.

### 3. Declarative Recipes (`wsp-recipe/v1`)

Instead of redistributing large derived weight binaries, `wsp-workbench` stores ~2 KB YAML **Recipes** (see [`recipes/SCHEMA.md`](../recipes/SCHEMA.md) for the full schema). A Recipe specifies:

- **`base_model`:** exact `model_id`, `arch`, and `num_layers`.
- **`max_rank`, `global_alpha`, `lora_dtype`:** rank cap and scaling/export settings.
- **`donors[]`:** one or more donor entries, each with:
  - `weight`: global multiplier.
  - `band_weights`: strictly disjoint singular-value band slices (`lo:hi` with `0 <= lo < hi <= 64`) to amplify or dampen specific spectral bands.
  - `layer_profile`: depth-dependent shaping (for example, `kind: ramp` to taper one donor down toward late layers while ramping another donor up).
  - `module_weights`: separate scaling for attention (`attn`) vs. MLP (`mlp`) projections.

Compile deterministically with `wsp weights build <recipe> --bases-dir ./bases --out ./out` (supports `--format peft`, `--format gguf`, and `--format merged`; CPU PyTorch works with zero GPU training).

### 4. Spectrum-Matched Random Controls & Scorecard Gates

When claiming a Cartridge actually transfers useful behavior (rather than just injecting generic weight noise), compare it against **both**:

1. The untouched **Base Checkpoint**, and
2. A **spectrum-matched random control** (`wsp weights build ... --randctrl-seed <seed>`), which preserves the singular-value spectrum of the compiled Cartridge while randomizing its directions.

Bundled catalog Recipes pair `recipe.yaml` with `scorecard.json` (`wsp-scorecard/v1`). Running:

```bash
wsp weights validate-recipe <slug-or-path> --require-scorecard-gates
```

verifies:

- `n_errors == 0`
- `vs_base`: positive `delta` and paired problem-cluster permutation `perm_p < 0.05`
- `vs_spectrum_matched_randctrl`: positive `delta` and paired permutation `perm_p < 0.05`
- `guardrails_passed == true`
- `recipe_sha256` matches the canonical SHA-256 of `recipe.yaml`

> **Scope note:** As documented in [`recipes/SCHEMA.md`](../recipes/SCHEMA.md), `validate-recipe` verifies the submitted scorecard schema, hash binding, and metrics — it trusts the recorded `guardrails_passed` boolean rather than independently re-running live benchmarks.

## Related Documents

- [`recipes/SCHEMA.md`](../recipes/SCHEMA.md) — `wsp-recipe/v1`, `wsp-scorecard/v1`, and pluggable catalog sources (`--catalog` / `WSP_CATALOG`).
- [`docs/benchmarks/`](benchmarks/) — recorded benchmark summaries and reports.
- [`docs/evolution-and-adaptation.md`](evolution-and-adaptation.md) — how Cartridges are mutated online under Canary Gate control.
- [`GLOSSARY.md`](../GLOSSARY.md) — canonical definitions of **Base Checkpoint**, **Donor Basis**, **Recipe**, **Cartridge**, and **Scorecard**.
