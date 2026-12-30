# evoswarm

A clean entryway to **[Legion](https://github.com/huggingface/legion)**, **[Msgboard](https://github.com/huggingface/msgboard)**, and sandboxed coding-agent swarms — with **[OpenEvolve](https://github.com/algorithmicsuperintelligence/openevolve)** as a first-class bolt-on and an optional **MCP server**.

It does **not** invent a new swarm schema or reimplement OpenEvolve:
- Swarms use **Legion's native `spec.yaml`** 1:1 (including per-role overrides for models, endpoints, limits, and environments).
- Evolution uses **OpenEvolve's native `initial_program` + `evaluator.py` + `config.yaml`** 1:1, so your own code and all upstream OpenEvolve examples work out of the box.

> [!WARNING]
> **Upstream stability:** `evoswarm` pins git commits of **[huggingface/legion](https://github.com/huggingface/legion)** (`0a195b7c`) and **[openevolve](https://github.com/algorithmicsuperintelligence/openevolve)** (`d3061981`). Both — especially Legion — are fast-moving, pre-1.0 projects whose config schemas and internal APIs change frequently. Expect breaking changes in this repo as upstream evolves.

![EvoSwarm Architecture](docs/assets/architecture.svg)

## Getting Started

**Prerequisites:** Python 3.12+, [`uv`](https://docs.astral.sh/uv/), Docker Desktop (for `--sandbox docker` and Legion swarms), and either a local OpenAI-compatible model server or an API key.

### 1. Clone and install

```bash
git clone https://github.com/Mad-Deecent/evoswarm.git && cd evoswarm
uv sync --extra dev --extra legion --extra mcp
```

*(If you only want the OpenEvolve bolt-on without Legion, Msgboard, or MCP, `uv sync --extra dev` is enough.)*

### 2. Pull (or build) the sandbox image

The image is multi-arch (`amd64` + Apple Silicon `arm64`) with Node 24, Pi `1.5.0`, Python 3, and `git`:

```bash
docker pull ghcr.io/mad-deecent/evoswarm-sandbox:latest
# Or build locally:
docker compose build sandbox
```

### 3. Start a local model (example: SmolSwarm-9B)

[SmolSwarm-9B](https://huggingface.co/HuggingFaceSwarms/SmolSwarm-9B-GGUF) is trained specifically for multi-agent swarms and runs comfortably on a MacBook with `llama.cpp` (`Q4_K_M`, ~6 GB):

```bash
llama-server -hf HuggingFaceSwarms/SmolSwarm-9B-GGUF:Q4_K_M \
  --alias smolswarm-9b --jinja --ctx-size 32768 --port 8000
```

Prefer another backend? Point `--base-url` at Ollama (`http://localhost:11434/v1`), LM Studio, vLLM, OpenRouter, or `https://api.openai.com/v1` with `OPENAI_API_KEY`.

### 4. Run your first sandboxed evolution

```bash
uv run evoswarm init ./demo --template evolve-quickstart
uv run evoswarm evolve demo/initial_program.py demo/evaluator.py \
  --config demo/config.yaml \
  --mode pi --sandbox docker --msgboard \
  --base-url http://localhost:8000/v1 \
  --model smolswarm-9b --no-thinking \
  --iterations 6 --max-token-budget 100000 \
  --out-dir runs/demo
```

- **Outputs:** `runs/demo/summary.json` (score, tokens, wall time), `runs/demo/best/best_program.py` (winning code), and `runs/demo/logs/` (full run log).
- **Zero-secret sandboxes & hard budgets:** On `local` and `docker` (or whenever `--max-token-budget` is set), `evoswarm` starts a host-side proxy (`HostLLMProxy`) and routes all `vllm`, `pi`, fallback, and swarm synthesizer calls through it. API keys never enter containers (they only see `EMPTY`), and `--max-token-budget` enforces atomic reservations across both JSON and SSE streaming responses.
- **Evaluator isolation:** `--eval-sandbox` defaults to `auto`, automatically mirroring `--sandbox` (`docker` runs evaluators in `--network none` containers; `substrate` runs in gVisor sandboxes; `local` runs on the host).
- **Tip — persistent board:** If you want a long-lived Msgboard across runs, run `docker compose --profile board up -d msgboard` (serves on `http://127.0.0.1:8765`).

## 3 Ways to Use It

### 1. Run a Legion Agent Swarm (1:1 `spec.yaml`)

Point at OpenAI, OpenRouter, Ollama, or any local OpenAI-compatible server:

```bash
# Generate a starter Legion spec.yaml for your task and budget tier (quick | standard | deep)
evoswarm recommend "solve and cross-check competition math problems" \
  --kind legion --backend docker --tier standard > spec.yaml

evoswarm swarm validate spec.yaml
evoswarm swarm run spec.yaml --prompt "Start collaborating on #general."
```

Switch `environment.backend` between `docker`, `podman`, or `substrate` (for Agent Substrate gVisor sandboxes).

### 2. Evolve Your Own Algorithm (1:1 OpenEvolve)

```bash
evoswarm init ./my-problem --template evolve-quickstart
evoswarm evolve my-problem/initial_program.py my-problem/evaluator.py \
  --config my-problem/config.yaml \
  --mode vllm            # or: pi | swarm
  --sandbox local        # or: docker | substrate
  --msgboard
```

| Mode | What it does |
| --- | --- |
| `vllm` | Fast single-shot code generation (OpenAI-compatible / vLLM, with `--enable-thinking` / `--no-thinking`). |
| `pi` | Multi-turn Pi coding agent that edits and verifies your file inside a sandbox (falls back to a single-shot rewrite if it exits without editing). |
| `swarm` | Parallel Pi specialists (`refiner`, `explorer`, `critic` by default) collaborating over `msgboard`, synthesized with optional `--synthesizer-model` and competitive selection (`--select-best`) so the best verified candidate wins. |

#### Heterogeneous & Multi-Cartridge Swarms (`wsp-evolve`)

Assign different models or hot-swappable LoRA cartridges per specialist role with repeatable `--role-model`, and optionally route synthesis to a stronger endpoint while keeping **every** call under one shared `--max-token-budget` (and zero secrets inside sandboxes):

```bash
evoswarm evolve my-problem/initial_program.py my-problem/evaluator.py \
  --mode swarm --sandbox docker --msgboard \
  --base-url http://localhost:8000/v1 \
  --role-model planner=cartridge-seed-r4 \
  --role-model solver=cartridge-oe-r16 \
  --role-model verifier=cartridge-nemotron-r16 \
  --synthesizer-model strong-synth-model \
  --synthesizer-base-url https://api.openai.com/v1 \
  --max-token-budget 150000 --select-best
```

Custom role keys (such as `planner` / `solver` / `verifier` generated by [`wsp-evolve`](https://github.com/Mad-Deecent/wsp-evolve)) automatically map to matching role prompts and work identically with 1:1 Legion `spec.yaml` files (`agents.roles.<name>.model`).

You can also import the factories directly into existing OpenEvolve Python code:

```python
from openevolve.api import run_evolution
from openevolve.config import Config
from evoswarm import OpenEvolveClientFactory

cfg = Config.from_yaml("config.yaml")
cfg.llm.models[0].init_client = OpenEvolveClientFactory(
    mode="pi",
    program_filename="initial_program.py",
    sandbox_backend="local",
)
result = run_evolution("initial_program.py", "evaluator.py", config=cfg)
```

### 3. Connect via MCP

Run `evoswarm mcp` (requires `evoswarm[mcp]`) from your IDE or coordinator agent to expose:
- `recommend_config` — generate a starter Legion `spec.yaml` or OpenEvolve `config.yaml`
- `validate_legion_spec` — check a Legion spec before running
- `start_swarm` / `start_evolve` — launch runs in the background
- `read_board` / `run_status` / `stop_run` — monitor Msgboard notes, inspect status, or cancel

Example MCP client config (Claude Code, Cursor, Codex, Antigravity):

```json
{
  "mcpServers": {
    "evoswarm": {
      "command": "uv",
      "args": ["run", "--directory", "/path/to/evoswarm", "evoswarm", "mcp"]
    }
  }
}
```

## Sandbox Backends

| Backend | Best for | Setup |
| --- | --- | --- |
| `local` | Fast iteration on trusted code only | None (temp dir with sanitized env; no filesystem/network boundary) |
| `docker` | Safer container isolation | Docker Desktop or Podman |
| `substrate` | Large-scale gVisor sandboxes with actor JWTs | Set `EVOSWARM_ATESPACE` and `EVOSWARM_ACTOR_ROUTER_HOST` |

`evoswarm evolve --sandbox substrate` works standalone out of the box. Pass `--proxy-advertise-host` to route `substrate` actor LLM traffic through `HostLLMProxy` to any host-reachable upstream (local LoRA server, Ollama, or cloud API) with zero secrets inside gVisor and one shared `--max-token-budget`. Using `environment.backend: substrate` inside `legion launch` currently requires the `Mad-Deecent/legion` fork (`feat/substrate-environment`) until upstream Legion adds third-party environment entry points.

## Early Empirical Results

Preliminary single-seed, target-budget (`150k` tokens/arm) ablation using `SmolSwarm-9B` (`--no-thinking`) on pinned upstream OpenEvolve tasks (`circle_packing` and `function_minimization`):

![Heterogeneous Synthesis and Competitive Selection](docs/assets/swarm-selection.svg)

![5-Arm Circle Packing Ablation Results](docs/assets/ablation-results.svg)

![Causal Isolation Matrix](docs/assets/causal-matrix.svg)

- **Collective intelligence is not automatically better than independent sampling.** On `circle_packing`, `Best-of-3` (`0.7086` at `160k` tokens) beat same-model `swarm` (`0.5719` at `481k` tokens) and narrowly edged out `swarm + stronger synthesizer` (`0.7042` at `179k` tokens) — though `swarm + stronger synth` finished **2.5× faster** (`5.4 min` vs `13.5 min`) and reached `0.7042` on iteration 1 (`94k` tokens).
- **Stronger synthesis beats same-model synthesis — but model strength alone beat both.** Swapping in `Qwen4-35B-A3B` strictly for synthesis jumped `circle_packing` from `0.5719` to **`0.7042` (+23.1%)**. However, in the follow-up **Causal Isolation Matrix** (`num_islands=1`, strict prompt-aware budget clamping holding Arms F/G at `149,871` & `149,466 / 150k`), single-shot **`Qwen4-35B-A3B` (Arm F)** won both raw score (**`0.9271`**, `92.7%` of AlphaEvolve's `2.635`) and efficiency (**`+0.3705 Δ/100k`**, `3.18×` higher than `SmolSwarm-9B` single-shot).
- **Competitive verification (`--select-best`) matters.** Across 11 real swarm iterations, synthesis beat the best individual **`7/11` (`63.6%`)** times (`4/4` with `Qwen4` in H1/H2); `--select-best` caught and saved the other **`4/11`** iterations where merging regressed. All swarm runs stored **`0` zero-score DB entries** with **`0` fallbacks** in **1.5–1.9× less wall time** (`261–321s` vs `485–501s`).
- **3-seed live Msgboard A/B (`circle_packing`, `max_turns=8`, `num_islands=1`, `iterations=2`):** Turning on live mid-turn `msgboard` communication worked end-to-end (**`18/18` specialists joined, `5` verified mid-turn specialist posts**), **but did not beat post-slot synthesis without live board**:
  - `H1` (`no-board`): **`0.5696 ± 0.0433`** (`+0.0751 ± 0.0189 Δ/100k`, `265k` tok, `357s`)
  - `H2` (`live-board`): **`0.5329 ± 0.1115`** (`+0.0629 ± 0.0502 Δ/100k`, `271k` tok, `389s`, posts `[3, 0, 2]`)
  - At `max_turns=8`, `--select-best` kept an individual specialist on **`10/12` (`83.3%`)** iterations (`synthesis` won only `2/12`), confirming the earlier single-run `0.9168` spike was high variance.
- **Heterogeneous specialist routing (`Arm H-mix`, `circle_packing`, `num_islands=1`):** Assigning `refiner=Qwen4-35B-A3B` while keeping `explorer`/`critic=SmolSwarm-9B` and `synthesizer=Qwen4-35B-A3B` scored **`0.6783`** (`+0.1013 Δ/100k`, `270s`, `302.5k` tok) — beating `3× SmolSwarm-9B` (`0.5992`), but still trailing single-shot `Qwen4-35B-A3B` (`0.9271`, `+0.3705 Δ/100k`).
- **Multi-domain upstream battery (`100k` target budget, `num_islands=1`, isolated evaluator, `--no-thinking`):**

| Task | `SmolSwarm-9B` `vllm` | `swarm + Qwen4` synth | `Qwen4-35B-A3B` `vllm` | Key finding |
| --- | :---: | :---: | :---: | --- |
| `k_module_problem` (combinatorial) | `1.0000` (`46.7k` tok) | `1.0000` (`189.8k` tok) | **`1.0000` (`24.8k` tok, `+4.03 Δ/100k`, `58s`)** | All solved; `Qwen4` won efficiency |
| `kissing_number` (11D geometry) | **`0.3710` (`220` pts, `53.1k` tok, `+0.69 Δ/100k`)** | `0.0371` (`22` pts, `313s`) | `0.0034` (`2` pts, `70.7k` tok) | **`SmolSwarm-9B` won cleanly**; `Qwen4` generated slow search loops that timed out |
| `heilbronn_triangle` (2D geometry) | `0.0000` (`60.6k` tok) | `0.0000` (`220.7k` tok) | `0.0230`* (`101.4k` tok, `229s`) | Only `Qwen4` broke `0.0` (borderline timeout) |

*\*Verified locally: `kissing_number` winners passed cleanly (`220` pts in `0.08s`; `22` pts in `<1 ms`), while `heilbronn_triangle` / `Qwen4` timed out at `60s` on independent local verification.*
- **Upstream Legion `SmallMath` compute-matched benchmark (`N=20` tasks, `SmolSwarm-9B`, `4` agents/task, `--no-thinking`, gVisor sandboxes; [report](docs/benchmarks/smallmath_n20_report.md) · [summary JSON](docs/benchmarks/smallmath_n20_summary.json)):** `team` (live `msgboard`) beat 1-round `parallel` on **`8/20` tasks with `0` regressions** (exact two-sided sign test `p = 0.0078`). However, adding a **compute-matched independent control (`parallel-iter`: `3` self-verification rounds, NO `msgboard`)** explained the **entire lift** while using **`17%` fewer output** and **`34%` fewer input tokens** than `team`:

| Mode (`4` agents/task) | Final agent acc (`N=80`) | `Vote@4` (`N=20`) | `Pass@4` (`N=20`) | Out tok (`in tok`) | Board msgs |
| --- | :---: | :---: | :---: | ---: | ---: |
| `parallel` (`1` round, no board) | `21/80` (`26.2%`) | `7/20` (`35.0%`) | `7/20` (`35.0%`) | `247.1k` (`2.00M`) | `0` |
| **`parallel-iter` (`3` self-verify rounds, no board)** | **`37/80` (`46.2%`)** | **`12/20` (`60.0%`)** | **`12/20` (`60.0%`)** | **`497.4k` (`7.52M`)** | **`0`** |
| `team` (live `msgboard`, up to `8m`) | `36/80` (`45.0%`) | `12/20` (`60.0%`) | `12/20` (`60.0%`) | `595.9k` (`11.46M`) | `113` |

*\*Paired `N=20` benchmark (`smallmath-0015`–`smallmath-0154`, final trial per agent, official Harbor offline verifier; `0` leaked actors). `team` vs `parallel`: `8` wins / `0` losses / `12` ties (`p = 0.0078`); `Vote@4` McNemar `p = 0.0625` (`5` vs `0`). `team` vs `parallel-iter`: **`3` `team` wins / `5` `parallel-iter` wins / `12` ties** (sign test **`p = 0.7266`**); `Vote@4` tied `12/20` vs `12/20` (McNemar **`p = 1.0000`**, `3` discordant each way). Two `parallel-iter` tasks (`0039`, `0063`) hit the `1200s` cap and were cleanly reaped.*
- **Arm I — 2×2 Factorial (`{base vs oe-r16}` × `{independent vs collaborative}`, `N=30` Python verification tasks, `3` agents × up to `2` rounds, `T=0.6`, `max_tokens=2048`, unpenalized; [summary JSON](docs/benchmarks/arm_i_factorial_summary.json)):** Isolated whether a zero-training LoRA cartridge (`oe-r16` on `R1-Distill-Qwen-1.5B`) interacts with shared Round-1 peer notes:

![Do 35 MB Adapters Help Small AI Teams — Arm I and Arm J Results](docs/assets/arm-i-j-factorial.svg)

| Cell | Model | Collab | R1 Acc | Final Agent Acc | `Pass@3` | `Vote@3` | GPU s / Vote Solve | Total Tokens |
| --- | --- | :---: | :---: | :---: | :---: | :---: | ---: | ---: |
| `A_base_indep` | `r1-distill-1.5b` | No | `23.3%` | `31.1%` (`28/90`) | `17/30` (`56.7%`) | `8/30` (`26.7%`) | `286.2s` | `281,631` |
| `B_wsp_indep` | `cartridge-oe-r16` | No | **`34.4%`** | `42.2%` (`38/90`) | **`19/30` (`63.3%`)** | `13/30` (`43.3%`) | `203.0s` | `282,390` |
| `C_base_collab` | `r1-distill-1.5b` | Yes | `17.8%` | `27.8%` (`25/90`) | `13/30` (`43.3%`) | `8/30` (`26.7%`) | `301.3s` | `309,768` |
| `D_wsp_collab` | `cartridge-oe-r16` | Yes | `28.9%` | **`46.7%` (`42/90`)** | **`19/30` (`63.3%`)** | **`15/30` (`50.0%`)** | **`179.2s`** | `304,940` |

*\*Paired permutation tests (`n_perm=20,000`, `0` leaked actors): Under collaboration, `oe-r16` beat base significantly on `agent_acc` (`D − C`: **`+18.9 pp`, `p = 0.0224`**), hit `50.0%` `Vote@3` (`+23.3 pp`, `p = 0.0666`), cut GPU time per `Vote@3` solve by **`-40.5%`** (`179.2s` vs `301.3s`), and posted a `+17.8 pp` Round-1 → Round-2 recovery (`+7.8 pp` in `B_wsp_indep`, `+10.0 pp` in `C_base_collab`). **Honest caveat:** the 2×2 interaction `(D − C) − (B − A)` was directionally positive on all three metrics (`+7.8 pp` `agent_acc`, `+6.7 pp` `Vote@3`, `+13.3 pp` `Pass@3`) but **not statistically significant at single-seed `N=30`** (`p = 0.3505`, `0.7535`, `0.4326`), and collaboration alone did not reach significance on either model (`C − A`: `p = 0.6373`; `D − B`: `p = 0.4728`).*
- **Arm J — Role-Specialized Cartridges vs. Homogeneous `oe-r16` (`N=60` paired episodes across seeds `3407` & `42`, `T=0.6`, `max_tokens=2048` unpenalized; [summary JSON](docs/benchmarks/arm_j_summary.json)):** **Negative finding** — assigning weaker single-donor adapters (`agent-2=nemotron-r16`, `agent-3=seed-r4`, `agent-1=oe-r16`) on one frozen base lost to running the strongest balanced cartridge (`oe-r16`) across all 3 roles with distinct prompts:

| Pooled Arm (`N=60`) | R1 Acc | Final Agent Acc (`N=180`) | `Pass@3` | `Vote@3` | GPU s / Vote Solve | Total Tokens |
| --- | :---: | :---: | :---: | :---: | ---: | ---: |
| **`J0_homo` (all `oe-r16`)** | **`30.6%`** | **`45.6%` (`82/180`)** | **`38/60` (`63.3%`)** | **`27/60` (`45.0%`)** | **`196.0s`** | **`601,550`** |
| `J1_hetero` (`oe` / `nemotron` / `seed`) | `24.4%` | `36.7%` (`66/180`) | `33/60` (`55.0%`) | `22/60` (`36.7%`) | `272.6s` | `663,419` |

*\*Paired `hetero − homo` (`N=60`, `n_perm=20,000`, `0` leaked actors): `agent_acc` `-8.9 pp` (`p = 0.0925`), `Vote@3` `-8.3 pp` (`p = 0.3619`), `Pass@3` `-8.3 pp` (`p = 0.3648`), `total_tokens` **`+1,031/ep` (`p = 0.0001`)**, `gpu_seconds` **`+11.7 s/ep` (`p < 0.0001`)**. Diagnostic: `agent-2` (`nemotron-r16`, no DLER conciseness taper) drove the regression (`28.3%` vs `46.7%` final, `13.3%` vs `33.3%` R1). Takeaway: multi-LoRA role heterogeneity only earns its keep when every role cartridge is individually strong and genuinely complementary — never substitute a weaker single-donor adapter just to add diversity.*
- **Bottom line:** Single-file evolutionary optimization rewards **different models on different problem shapes** (`Qwen4-35B-A3B` on `circle_packing` & `k_module_problem`, `SmolSwarm-9B` on `kissing_number` where fast valid constructions beat slow search loops), and compute-matched **single-shot or iterative self-verification beat peer `msgboard` chat on both benchmarks tested so far** (`circle_packing` and `SmallMath`). Live `msgboard` works reliably inside gVisor sandboxes (`113` verified posts across `20` tasks), so treat it as a tool for **distinct-subtask decomposition** rather than an automatic accuracy boost — and always keep `--select-best` on in evolutionary runs.

## Upstream Benchmarks

Instead of hardcoding toy puzzles, `scripts/upstream_battery.py` fetches and verifies pinned examples straight from upstream OpenEvolve (`12` tasks across optimization, geometry, combinatorics, DSP, linear algebra, and Rust — including `function_minimization`, `circle_packing`, `k_module_problem`, `alphaevolve_math_problems/*`, `signal_processing`, `algotune/lu_factorization`, and `rust_adaptive_sort`) and upstream Legion (`7` experiments: `smallmath`, `s3-maze`, `s3-aggregation`, `escape-room`, `programbench`, `aops-math`, `mini-swarm`):

```bash
python scripts/upstream_battery.py list --pure-numpy
python scripts/upstream_battery.py fetch openevolve all --pure-numpy
python scripts/upstream_battery.py fetch legion all
python scripts/upstream_battery.py verify --dest .cache/upstream --sandbox docker
```

Run reproducible, resumable multi-task comparisons across any subset of tasks and arms with `scripts/run_battery.py` (parity-gated, normalized `num_islands`, shared token cap, JSON manifest + Markdown report):

```bash
uv run python scripts/run_battery.py \
  --tasks k_module_problem,alphaevolve_math_problems/heilbronn_triangle \
  --arms vllm-small:vllm:smolswarm-9b \
  --arms swarm-synth:swarm:smolswarm-9b:qwen4-35b-a3b \
  --base-url http://localhost:8000/v1 \
  --sandbox docker --max-token-budget 100000 --out-dir runs/battery
```

## Credits

- **[Hugging Face Legion](https://github.com/huggingface/legion)** & **[Msgboard](https://github.com/huggingface/msgboard)** — multi-agent spec, harnesses, and peer message board.
- **[OpenEvolve](https://github.com/algorithmicsuperintelligence/openevolve)** (`Apache-2.0`) — the evolutionary engine behind `evoswarm evolve`.
- **[SwarmEvolve](https://arxiv.org/abs/2611.08483)** — inspiration for specialist roles and concise note synthesis.
- **[Pi](https://www.npmjs.com/package/@earendil-works/pi-coding-agent)** — coding agent running inside sandboxes.

## License

[MIT + NO CLAUDE License (MITNC-1.0)](LICENSE) (`SPDX-License-Identifier: LicenseRef-MITNC-1.0`). Applies to `evoswarm`'s bridge code only; upstream projects keep their own licenses.
