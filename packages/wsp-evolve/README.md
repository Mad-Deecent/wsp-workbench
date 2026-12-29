# `wsp-evolve`

[![CI](https://github.com/Mad-Deecent/wsp-evolve/actions/workflows/ci.yml/badge.svg)](https://github.com/Mad-Deecent/wsp-evolve/actions/workflows/ci.yml)
[![Open Quickstart In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Mad-Deecent/wsp-evolve/blob/main/notebooks/01_colab_t4_quickstart.ipynb)
[![Open Custom Recipe In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Mad-Deecent/wsp-evolve/blob/main/notebooks/02_custom_recipe_and_evoswarm.ipynb)

**Zero-training Weight-Space Programming (WSP) cartridge compiler, declarative recipe catalog, and EvoSwarm distillery.**

`wsp-evolve` extracts compact, hot-swappable PEFT/vLLM LoRA cartridges (`9–35 MB`) directly from differences between a base model and one or more RL post-trained donor checkpoints using streaming SVD — **zero gradient descent, zero fine-tuning, `<1.5 GB` host RAM**.

## In Plain English

Instead of downloading and running several separate multi-GB checkpoints, load **one** base model once and snap on tiny **`9–35 MB` behavioral "cartridges"** (LoRA adapters) compiled from compatible open RL checkpoints in ~60 seconds — **zero fine-tuning, zero training data needed**. Export the same `~2 KB` YAML recipe to **vLLM**, **PEFT**, **`llama.cpp`**, **Ollama**, or **LM Studio**.

![How wsp-evolve works: zero-training behavioral cartridges](docs/assets/how_wsp_works.svg)

## Will This Help Me?

- **Good fit:**
  - You run small local models (`1.5B–7B`) on an **8–16 GB consumer GPU** (e.g. RTX 4070), **Apple Silicon**, or a **free Colab T4** and want faster, sharper reasoning or cleaner tool calls without swapping full checkpoints.
  - You already have a base model plus one or more compatible post-trained/RL donor checkpoints sharing the same tokenizer and embedding interface (checked automatically by `wsp check`).
  - You want **reproducible, auditable recipes** (`recipe.yaml` + `scorecard.json`) rather than opaque multi-GB fine-tuned weight dumps.
- **Not a fit:**
  - It will **not** turn a `1.5B` model into a frontier `70B+` or cloud reasoning model.
  - It does **not** invent capabilities absent from the donor checkpoints or bridge rotated-ABI teacher distillations (use `wsp check` first to confirm `GREEN` / `YELLOW`).
  - It is still early-stage research tooling (`v0.1.0`), not a one-click desktop app.

## What Is Verified vs. In Progress

| Capability | Status | Evidence & Remaining Gap |
| :--- | :---: | :--- |
| **Single-turn STEM + guardrail + speed lift** (`PEFT` / `vLLM`, `bf16`) | **Verified** | `oe-tapered-safe-r16` (`35.27 MB`, `r=16`): `micro_stem` `+17.32 pp` vs base (`40.55%` vs `23.23%`, `p=5e-5`), `+18.37 pp` vs 3-seed spectrum-matched random control (`p=5e-5`), `-49.1%` GPU wall-clock, `6/6` guardrails PASS (`N=179` locked holdout). |
| **GGUF v3 LoRA export** (`--format gguf` for `llama.cpp` / Ollama / LM Studio) | **Spec-verified & unit-tested** | Binary format verified against upstream `llama.cpp` (`convert_lora_to_gguf.py` / `src/llama-adapter.cpp`) with roundtrip tests (`fp32`/`fp16`/`bf16`) and `llama` RoPE permutation. **Pending:** end-to-end accuracy parity check on live quantized (`Q4_K_M` / `Q8_0`) base GGUFs. |
| **Multi-turn role-specialized swarms** (`planner` / `solver` / `verifier` via EvoSwarm + Legion) | **Tested (mixed)** | Track 1 holdout (`N=30` × `2` seeds = `60` ep/arm, `r1-distill-1.5b`; [summary JSON](docs/benchmarks/track1_holdout_summary.json)): **`oe-tapered-safe-r16`** won #1 (**`63.3%`** vs `38.3%` base `p=0.0049` and `40.4%` random control `p=0.0253`); **`base_decode_ctrl`** hit `60.0%`; **`oe-r16 + decode_ctrl`** showed negative synergy (`53.3%`). **Arm I 2×2** (`N=30`, `3` agents × `2` rounds; [Arm I JSON](docs/benchmarks/arm_i_factorial_summary.json)): under collab, `oe-r16` beat base (`agent_acc` `46.7%` vs `27.8%`, `p=0.0224`, `-40.5%` GPU-s/`Vote@3` solve); 2×2 interaction directionally positive (`+7.8`/`+6.7`/`+13.3 pp`) but non-significant at `N=30`. **Arm J Role-Specialization Gate** (`N=60` paired, `2` seeds; [Arm J JSON](docs/benchmarks/arm_j_summary.json)): **negative** — mixing weaker `nemotron-r16` / `seed-r4` (`36.7%` `agent_acc`, `36.7%` `Vote@3`, `663.4k` tok) lost to homogeneous `oe-r16` across all 3 roles (`45.6%`, `45.0%`, `601.6k` tok; `+1,031 tok/ep`, `p=0.0001`). |

> **Prerequisite:** Bring **1 or more compatible checkpoints** post-trained from the same base model (sharing its embedding/`lm_head` interface and tokenizer). `wsp check` verifies this in ~30 seconds before you spend GPU time. It does *not* invent skills absent from the donors or bridge rotated-ABI teacher distillations.

---

## Install

```bash
# Core CLI + streaming SVD engine + curated recipes
uv tool install .

# Development / editable install with Colab/PEFT and HF Hub extras
uv pip install -e ".[peft,hub,dev]"
```

| Environment | Notes |
| --- | --- |
| **Free Google Colab T4 (`sm_75`)** | Streaming `safe_open` keeps host RAM `<1.5 GB`; `lora_dtype="auto"` automatically picks **`fp16`** (10 mantissa bits, faster & finer than `bf16` on Turing). See [`notebooks/01_colab_t4_quickstart.ipynb`](notebooks/01_colab_t4_quickstart.ipynb). |
| **Ampere / Hopper / Blackwell (`sm_80+`)** | `lora_dtype="auto"` picks **`bf16`**; serve cartridges via `vLLM --enable-lora` using `VLLMHotSwapBackend`. |
| **CPU-only laptops** | Works out of the box for `wsp check`, `wsp cache-basis`, `wsp build`, and `wsp validate-recipe`. |

---

## 30-Second CLI Walkthrough

```bash
# 1. Pre-flight ABI & spectral-concentration gate (GREEN / YELLOW / RED)
wsp check Qwen/Qwen2.5-1.5B hkust-nlp/Qwen-2.5-1.5B-SimpleRL-Zoo

# 2. Browse curated recipes (bundled default, local dir, GitHub repo, or HTTPS URL)
wsp list-recipes
wsp list-recipes --catalog github:Mad-Deecent/wsp-evolve

# 3. Validate a recipe & its catalog scorecard gates
wsp validate-recipe r1-distill-qwen-1.5b/oe-tapered-safe-r16 --require-scorecard-gates
wsp validate-recipe https://raw.githubusercontent.com/Mad-Deecent/wsp-evolve/main/recipes/qwen2.5-1.5b/simplerl-band0-4/recipe.yaml --require-scorecard-gates

# 4. Cache a donor's top-64 SVD basis (streaming) & compile a PEFT/vLLM cartridge
wsp cache-basis --base Qwen/Qwen2.5-1.5B --donor hkust-nlp/Qwen-2.5-1.5B-SimpleRL-Zoo --out ./work/bases/simplerlzoo
wsp build qwen2.5-1.5b/simplerl-band0-4 --donor-basis simplerlzoo=./work/bases/simplerlzoo --out ./work/cartridges/b0_4

# 5. Generate a QR+SVD spectrum-matched random control for rigorous testing
wsp build qwen2.5-1.5b/simplerl-band0-4 --donor-basis simplerlzoo=./work/bases/simplerlzoo \
  --out ./work/cartridges/b0_4_rand --randctrl-seed 3407

# 6. Export a standalone GGUF v3 LoRA adapter for llama.cpp / Ollama / LM Studio
wsp build qwen2.5-1.5b/simplerl-band0-4 --donor-basis simplerlzoo=./work/bases/simplerlzoo \
  --format gguf --out ./work/cartridges/b0_4.gguf
# llama-server -m Qwen2.5-1.5B-Q4_K_M.gguf --lora ./work/cartridges/b0_4.gguf
# Ollama Modelfile:
#   FROM qwen2.5:1.5b
#   ADAPTER ./work/cartridges/b0_4.gguf

# 7. Scaffold a 1:1 EvoSwarm + Hugging Face Legion multi-cartridge workspace
wsp init-evoswarm ./my_swarm_ws --recipe r1-distill-qwen-1.5b/oe-tapered-safe-r16

# 8. Publish a compiled cartridge (auto-generates model card README.md)
wsp push ./work/cartridges/b0_4 hf://your-user/qwen2.5-1.5b-wsp-b0-4 --private --dry-run
wsp push ./work/cartridges/b0_4.gguf github://your-user/my-cartridges@v0.1.0 --dry-run
wsp push ./work/cartridges/b0_4 s3://my-bucket/cartridges/b0_4 --endpoint-url http://minio:9000 --dry-run
```

---

## Curated Recipe Catalog (`recipes/`)

Pre-built PEFT & GGUF cartridges live in the **[`wsp-evolve` Cartridges Collection on Hugging Face](https://huggingface.co/collections/btdeviant/wsp-evolve-cartridges)**.

Instead of redistributing derived weights, `recipes/` stores **declarative ~2 KB YAML recipes** (`wsp-recipe/v1`) paired with verified **`scorecard.json`** files (`wsp-scorecard/v1`) and a static **`catalog.json`** index (`wsp-catalog/v1`). No central server is required: point `--catalog` (or `WSP_CATALOG`) at any local directory, `github:owner/repo[@ref][:subdir]`, or static HTTPS URL. See [`recipes/SCHEMA.md`](recipes/SCHEMA.md) for the catalog index format and PR submission checklist.

| Slug | Base | Size / Rank | Key Holdout / Eval Result | Guardrails |
| --- | --- | :---: | :--- | :---: |
| `r1-distill-qwen-1.5b/oe-tapered-safe-r16` | `R1-Distill-Qwen-1.5B` | `35.27 MB` (`r=16`) | Opposing depth ramps (`Nemotron` down, `DLER` up, `DeepScaleR` mid-MLP); `micro_stem` `+17.32 pp` vs base (`p=5e-5`), `-49.1%` GPU wall-clock, `JSON-ToolCall` `75.00%`, `HumanEval` `78.75%` (`N=179` locked holdout) | **PASS** |
| `r1-distill-qwen-1.5b/balanced-seed-r4` | `R1-Distill-Qwen-1.5B` | `8.85 MB` (`r=4`) | Ultra-compact 2-donor STEM preset (`micro_stem` `40.75%`, tied with `oe-tapered-safe-r16`); `JSON-ToolCall` fell to `56.25%` vs base `66.67%` | Preset only |
| `qwen2.5-1.5b/simplerl-band0-4` | `Qwen2.5-1.5B` | `r=4` (`0:4`) | Top 4 singular directions recover `84.1%` of `bf16` RL lift (`16.92%` vs `2.69%`, `p=5e-5`; `N=130`); note heavy termination/looping relief (`74.0% → 46.9%` max-token hits) | **PASS** |
| `qwen3-8b/gguk2on-math-r16` | `Qwen/Qwen3-8B` | `83.31 MB` (`r=16`) | Pure RLVR math specialist ([HF](https://huggingface.co/btdeviant/qwen3-8b-wsp-gguk2on-math-r16)); **pooled** `20 dev + 30 holdout` × `4` seeds task-clustered coding `+13.0 pp` vs base (`81.5%` vs `68.5%`, `p=0.00295`), `+15.5 pp` vs randctrl (`p=0.00365`), `1/200` trunc vs `33/200`, `-45.3%` tokens; **holdout-only** (`30×4`): `82.5%` vs `70.8%` base (`p=0.038`), `70.0%` randctrl (`p=0.0622`), `-48.7%` tokens; caveat: tool abstention drops to `1/16` (`32/32` real calls pass) | **PASS*** |
| `qwen3-8b/nemotron-orch-r16` | `Qwen/Qwen3-8B` | `83.31 MB` (`r=16`) | Pure orchestrator specialist ([HF](https://huggingface.co/btdeviant/qwen3-8b-wsp-nemotron-orch-r16)); `-36.2%` tool tokens vs base (`p=0.00025`), `-28.3%` vs randctrl (`p=0.00085`) at matched observed accuracy (`83.3%`) & safe abstention (`8/16`; equal point estimates do not establish statistical equivalence; `0` trunc vs `3`; `N=48`); `+43.8 pp` safer abstention vs `gguk2on-math-r16` (`p=0.0169`) | **PASS*** |

*Note on catalog scorecard gates vs. Phase 9 research bar:* `recipes/` is the **default bundled catalog** in this repository; users can point `--catalog` at any local folder, GitHub repo, or static HTTPS URL. A **`PASS`** badge above means the recipe clears the **catalog scorecard gates** in [`recipes/SCHEMA.md`](recipes/SCHEMA.md) (`0` errors, `p<0.05` vs base & spectrum-matched random control, `guardrails_passed: true`, matching recipe SHA). For `1.5B` recipes, `guardrails_passed` reflects the 6/6 `wsp-quantum` behavioral guardrails (HumanEval, IFEval, JSON-ToolCall, macro-OOD, looping, truncation). **`PASS*` (`Qwen3-8B`):** the `8B` screening suite did **not** run HumanEval/IFEval/macro-OOD; instead each `scorecard.json` records the exact checks run (coding, truncation, token efficiency, tool schema/disambiguation, and abstention — explicitly noting `gguk2on-math-r16`'s `1/16` abstention regression as a known trade-off). That is also distinct from the original `wsp-quantum` **Phase 9 strict 4-gate check**, which returned `all_4_gates_passed: false` because `oe-tapered-safe-r16` tied/trailed the compact `8.85 MB` `r=4` seed by `0.20 pp` on single-turn STEM (`40.55%` vs `40.75%`, `p=1.0`) — instead winning on guardrail preservation (`JSON-ToolCall` `56.25% → 75.00%`), solved tokens (`-12.5%`), and GPU wall-clock (`-49.1%` vs base). On the newer multi-turn Track 1 holdout, `oe-tapered-safe-r16` outperformed `balanced-seed-r4` (`63.3%` vs `56.7%`).

*Terminology precision:* `mean_rel_fro` (`||ΔW||_F / ||W||_F`) measures **relative weight displacement** across the matrix (not parameter sparsity), and `mean_stable_rank` (`||ΔW||_F² / ||ΔW||_2²`) measures **spectral concentration / effective rank** (not a literal count of capabilities).

---

## Architecture (4 Deep-Module Seams)

![wsp-evolve multi-cartridge architecture and 4 deep-module seams](docs/assets/architecture_multi_cartridge.svg)

- **`src/wsp_evolve/arch.py` (`ArchSpec`):** Data-driven taxonomy auto-detected from `config.json` (`qwen2`, `llama`, `gemma2`, `phi3`, `generic_decoder`) + `register_arch()` for custom families.
- **`src/wsp_evolve/exporters.py` (`CartridgeExporter`):**
  - `peft` (`PeftLoRAExporter`): standard `adapter_config.json` + `adapter_model.safetensors`, zero-padding packed groups (`qkv_proj`, `gate_up_proj`) for fused loaders.
  - `gguf` (`GGUFLoRAExporter`): pure-Python zero-dependency GGUF v3 LoRA adapter writer (`--format gguf`) for `llama.cpp`, Ollama, and LM Studio, supporting `fp32`/`fp16`/`bf16`, exact GGML dimensions (`ne[0]`, `ne[1]`), `adapter.lora.alpha` scaling, and `llama`-family RoPE row permutation on `q_proj`/`k_proj`.
  - `merged` (`MergedCheckpointExporter`): streaming full-checkpoint merge with **`base_config_sha256` verification** and a **`bf16` ULP-snapping safety block** when relative weight displacement `< 0.2%`.
- **`src/wsp_evolve/backends.py` (`EvalBackend`):** `VLLMHotSwapBackend` (`/v1/load_lora_adapter`, `/v1/unload_lora_adapter`, `/v1/models`) and in-process `PeftTransformersBackend` (Colab T4 friendly).
- **`src/wsp_evolve/proxy.py` (`wsp proxy`):** Decoupled lazy-loading LoRA cartridge routing proxy (`CartridgeResolver`, `LoraSlotPool`, `CartridgeProxyServer`) mapping OpenAI `model` aliases (`role/explorer`, `role/critic`, `role/refiner`) onto one or more multi-LoRA vLLM replicas with `.safetensors`-only validation, single-load locking, ref-counted LRU eviction, sticky replica affinity, and loopback-only `/admin/swap` shadow/drain hot-swaps.
- **`src/wsp_evolve/publishers.py` (`CartridgePublisher`):** Pluggable `wsp push` adapters for Hugging Face (`hf://`, `.[hub]`), GitHub Releases (`github://`, pure stdlib), and S3 / S3-compatible stores (`s3://`, `.[s3]`), with staged `README.md` model cards, optional `scorecard.json` provenance, and `--dry-run`.
- **`src/wsp_evolve/evoswarm_bridge.py` (`EvoSwarm` + `Legion`):** Generates 1:1 `initial_program.py` + `evaluator.py` + `config.yaml` (plus Stage-2 `T=0.6, k=4` mirage filter) and a **multi-cartridge Legion `spec.yaml`** routing `planner`, `solver`, and `verifier` roles to distinct LoRA cartridges on one shared `vLLM --enable-lora` base model.

---

## Notebooks

- [`notebooks/01_colab_t4_quickstart.ipynb`](notebooks/01_colab_t4_quickstart.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Mad-Deecent/wsp-evolve/blob/main/notebooks/01_colab_t4_quickstart.ipynb) — Run `wsp check`, cache SVD basis, compile a cartridge, and hot-swap in-process on a free Colab T4.
- [`notebooks/02_custom_recipe_and_evoswarm.ipynb`](notebooks/02_custom_recipe_and_evoswarm.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Mad-Deecent/wsp-evolve/blob/main/notebooks/02_custom_recipe_and_evoswarm.ipynb) — Author a custom `recipe.yaml`, generate a QR+SVD spectrum-matched random control, and scaffold an `evoswarm` + Legion workspace.

---

## Credits & License

Builds on:
- [`Mad-Deecent/wsp-quantum`](https://github.com/Mad-Deecent/wsp-quantum) (archived experimental notebook & Phase 1–9 results)
- [`Mad-Deecent/evoswarm`](https://github.com/Mad-Deecent/evoswarm) (OpenEvolve + Hugging Face Legion + sandboxed swarm runner)
- [Task Arithmetic (`arXiv:2212.04089`)](https://arxiv.org/abs/2212.04089) & [`thomasgauthier/LoRD`](https://github.com/thomasgauthier/LoRD) (post-hoc SVD-to-LoRA extraction)
- [*Steering Out of the Loop* (`arXiv:2611.38097`)](https://arxiv.org/abs/2611.38097) (independent convergence on termination/looping relief)
- [OpenEvolve](https://github.com/algorithmicsuperintelligence/openevolve) & [Hugging Face Legion](https://github.com/huggingface/legion)

Licensed under **MITNC-1.0** (`LICENSE`).
