# Test D Finding: Collaborative Division of Labor on Structured LWE Recovery

## Takeaway

- **What worked:** On an unseen 200-instance structured-LWE benchmark (`FrontierCS-2/lwe_structured_recovery`, 10 mathematical families, prompt-only with no Cartridges and no C/lattice libraries), collaborative division of labor **doubled** `meta-models/Muse-Glimmer-1.5-30B-NVFP4` inside the exact same 30-minute wall clock: **`43/200` (`21.5%`) → `55/200` (`27.5%`) → `86/200` (`43.0%`)**. Splitting 12 agents into 3 specialist 4-agent squads with dedicated channels cut duplicate submissions by **60%** (`503 → 201`) and unlocked two entire families (`small_alphabet:balanced_exact_weight_signed` `7/7`, `sparse_small_alphabet:balanced_exact_weight_signed` `7/7`) that scored `0%` in both `solo_1` and `ensemble_4`.
- **What hit a floor and why:** `Nanbeige/Nanbeige4.3-3B` scored **`0/200` (`0.0%`)** across all three topologies (`solo_1`, `ensemble_4`, and `swarm_12`). Transcripts show every agent stalled debugging basic modular-arithmetic, RREF, or LLL prototypes (spending `92K–217K` completion tokens and completing only `5–11` turns per agent in `swarm_12`) with near-zero board coordination (`0`, `1`, and `3` messages total; `0` shared snippets). Multi-agent orchestration amplifies existing base-model competence; it cannot rescue a prompt-only model sitting below the task's coding/math competence floor.
- **Single clearest next step:** Close the prompt-only Test D cohort and keep `Nanbeige4.3-3B` prompt-only LWE retired. Next high-signal experiments are either **(a)** testing complementary weight-space Cartridges and/or solver tools (`gcc`/`fplll`) on LWE, or **(b)** advancing open tracks **Test A** (8B dual-Cartridge complementary team), **Test C1/C2** (C99 / Lean4), and **Test E** (`AHC044 → AHC071 → AHC073`).

---

## Preregistered 30-Minute Cohort

All 6 arms used identical pinned inputs and unchoked reasoning budgets (`config_sha256`: `2aa0a4865f03cae810a951e648f17c9d5e6d49ca5022dda066cdb356a3c93ead`, `catalog_sha256`: `318f32b68e8a30c6bcd5867c89eb10d87a5472614401f4e6df0f55356cdc98a6`, git SHA `d14c2a1`): `wall_clock_s=1800`, `max_turns=60`, `context_window=65536`, `max_tokens=16384`, `output_budget=131072`, `thinking_mode=true`, `preserve_thinking=true`, Python + NumPy + SciPy sandbox (no `gcc`/`fplll`).

| Model | Topology | Solved / 200 | Score | Invalid | Duplicates | Board Msgs | Snippets (Fetches) | Total Tokens (Completion) | Parity |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Muse-Glimmer-1.5-30B-NVFP4` | `solo_1` | **43 / 200** | 21.5% | 0 | 4 | 0 | 0 (0) | 1,417,732 (32,237) | Pass |
| `Muse-Glimmer-1.5-30B-NVFP4` | `ensemble_4` | **55 / 200** | 27.5% | 0 | 503 | 67 | 6 (5) | 5,243,353 (101,368) | Pass |
| `Muse-Glimmer-1.5-30B-NVFP4` | `swarm_12` | **86 / 200** | **43.0%** | 0 | 201 | 126 | 16 (4) | 19,338,360 (300,600) | Pass |
| `Nanbeige/Nanbeige4.3-3B` | `solo_1` | **0 / 200** | 0.0% | 0 | 0 | 0 | 0 (0) | 877,953 (92,713) | Pass |
| `Nanbeige/Nanbeige4.3-3B` | `ensemble_4` | **0 / 200** | 0.0% | 0 | 0 | 1 | 0 (0) | 2,229,298 (216,598) | Pass |
| `Nanbeige/Nanbeige4.3-3B` | `swarm_12` | **0 / 200** | 0.0% | 0 | 0 | 3 | 0 (0) | 2,014,364 (171,376) | Pass |

*Separate feasibility pilots (excluded from the preregistered 30-minute cohort):* `pilot-glimmer-ens4-v2` (`10 min`, `31/200`, `15.5%`, `1.74M` tokens, parity pass) and `pilot-nanbeige-ens4` (`5 min`, `0/200`, `0.0%`, `353K` tokens, parity pass).

## Why `swarm_12` Worked on `Muse-Glimmer-1.5-30B-NVFP4`

- **All 3 specialist squads contributed:** `small-matrix-squad: 37`, `sparse-squad: 29`, `dense-lattice-squad: 20`.
- **All 4 roles contributed:** `solver: 33`, `analyst: 30`, `verifier: 15`, `builder: 8` (`11/12` agents solved at least one verified witness).
- **Dedicated squad channels cut contention:** Moving from one shared `#coord` channel (`ensemble_4`, `503` duplicates) to 3 squad channels + `#coord` (`swarm_12`, `104` `#coord` + `9`/`7`/`6` squad msgs) dropped duplicate submissions by **60%** (`201`).
- **Four families reached 100%:** `small_alphabet:balanced_exact_weight_signed` (`7/7`, vs `0/7` solo and `0/7` ensemble), `sparse_small_alphabet:balanced_exact_weight_signed` (`7/7`, vs `0/7` solo and `0/7` ensemble), `small_alphabet:exact_weight_alphabet` (`13/13`), and `sparse_small_alphabet:exact_weight_alphabet` (`13/13`).

## Limitations

- Single 30-minute run per arm (matched wall-clock budget, not matched total-token budget: `swarm_12` consumed `13.6×` more tokens than `solo_1` on `Muse-Glimmer-1.5-30B-NVFP4`).
- Prompt-only baseline with no specialist Cartridges and no native C/lattice tooling (`gcc`/`fplll`).
- On `Nanbeige4.3-3B`, the 30-minute horizon yielded only `5–11` turns per agent in `swarm_12`.

## Artifacts

- Structured audited summary: [`docs/benchmarks/lwe_collab_swarm_test_d.json`](../benchmarks/lwe_collab_swarm_test_d.json)
- Experiment driver: [`hack/experiments/lwe_collab_swarm/`](../../hack/experiments/lwe_collab_swarm/)
- Upstream verifier: `FrontierCS-2/tasks/lwe_structured_recovery/judge/evaluator.py`
