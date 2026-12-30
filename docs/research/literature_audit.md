# Literature Audit, Private Deployment Check & Q4 Preregistration

**Audit Date:** 2026-12-30  
**Scope:** Re-anchoring `wsp-workbench` around a **hardware-agnostic, privately deployable platform** (original research is secondary), auditing `Q1`–`Q5` against primary published work and preprints, auditing real outbound/network surfaces in `src/wsp_workbench/`, and proposing a preregistered 4-arm `Q4` comparison.

> **Mission Correction (2026-12-30):** **WSP Workbench is a hardware-agnostic, privately deployable platform for making advanced weight-space programming, collaborative agents, and adaptive optimization accessible, reproducible, and operationally practical.** Original research is secondary. *Minimize the infrastructure required to get started without constraining the infrastructure available to scale.* Prescriptive single-GPU/consumer-VRAM eligibility gates have been removed; peak VRAM/RAM, throughput, concurrency scaling, and wall-clock time are reported as operator-facing deployment-profile diagnostics. See [`docs/research/architecture_review.md`](architecture_review.md) for the revised build-vs-adopt-vs-remove review.

---

## Executive Summary

1. **Established science is an asset, not a liability:** Most foundational weight-space techniques (`Q1`, multi-donor merging, evolutionary search, test-time memory) already have strong published priors. Our goal is to reproduce, simplify, and adapt the highest-utility techniques for private, hardware-agnostic deployments — never to manufacture novelty.
2. **Standout engineering finding — `TTME` (`arXiv:2610.32046`):** In head-to-head tests inside `TTT-Discover` and `ThetaEvolve`, **frozen-weight Test-Time Memory Evolution (`TTME`)** beat test-time RL on all 5 math discovery tasks while cutting **FLOPs by 82.8–84.6%** and **runtime by 47.7–58.4%** (`Qwen3-8B`, zero backprop!). Adding TTT *on top of* TTME actually degraded results. This makes **Arm B (frozen specialists + TTME evolving external memory)** a first-class competitor — and likely default user workflow — in `Q4`.
3. **Incorrectly closed conclusion corrected (`OPD`):** Our prior note that *"OPD updates fall outside the low-rank transfer regime"* was **unsupported and is retracted**. Historical `Nanbeige` failures involved multi-stage **off-policy KD + RL** (`9.9%` `embed_rel_fro`) and **512K continued pretraining + 33B OPD + RL** (`45.1%` `embed_rel_fro`). [Cai et al. (`arXiv:2605.11739`)](https://arxiv.org/abs/2605.11739) showed pure, pattern-aligned OPD is *more* spectrally concentrated and induces *less* embedding drift than pure RL on 1.5B–32B models (`0.9752` vs `0.9421` cosine sim on 8B). Reopening narrowly as **`Test O1`**.
4. **4 concrete private-deployment gaps found in code:** Core wheel is lean (4 deps) and telemetry is opt-in, **but** we verified: (a) `cli.py:1042–1044` defaults to `gpt-4o-mini` / `https://api.openai.com/v1`; (b) `pyproject.toml:51–56` pins `[evolve]` and `[legion]` via `git+https://github.com/...`; (c) `weights/core.py`, `weights/catalog.py`, and `serving/proxy.py` allow fallback HF/GitHub egress without a strict `--offline`/`WSP_OFFLINE=1` kill-switch; (d) `DockerSandbox` defaults to `network="bridge"` (`docker.py:66`) rather than `"none"`.
5. **Revised decision order before substantial compute:** Fix private-deployment defaults + PR #41 harness blockers (`P0`) → run low-compute pure-OPD donor check `Test O1` (`~1.5–2 GPU-hr`, `P1`) → run `Q4` 4-arm equal-compute comparison (**A** Frozen / **B** Frozen + TTME Memory / **C** Random + Canary / **D** Telemetry-Guided + Canary, `~21.5–22 GPU-hr` incl. Phase 0 + pilot + `N=6`, `P2`).
6. **Completed Q3 unchoked audit (`run-q3-cp-think32k-e21de6a3`):** `seed_3001_base` completed cleanly with **`0/12` truncations** (vs `72/72` under the old 6K cap), `combined_score=0.6464` (`+0.2746` over `0.3718` baseline, `sum_radii=1.7034`, `~10.8K` completion tokens/iter), definitively confirming the 6K truncation confound. `circle_packing_n26` (`Q3`) is now retired.

---

## 1. Primary Prior-Art Matrix & Adaptation Strategy

All entries below were checked against primary PDFs/HTML full texts, comparing actual methods, controls, compute budgets, and limitations.

### A. Test-Time Adaptation, Memory & Evolutionary Discovery (Core `Q4` Survey)

| Work & Source | Method, Controls & Compute Budget | Key Verified Results | Limitations | Action for Private, Hardware-Agnostic Deployment |
| :--- | :--- | :--- | :--- | :--- |
| **TTT-Discover** ([`arXiv:2601.16175`](https://arxiv.org/abs/2601.16175), Yuksekgonul et al., Feb 2026) | Test-time RL (`LoRA r=32`, entropic max-seeking `J_β(θ)` + adaptive KL + `PUCT` max-value state reuse) on `gpt-oss-120b` via Tinker API. **50 steps × 512 rollouts = 25,600 rollouts (~$500/problem)**, 32K ctx (`26K` prompt+think cap). | New SOTA on Erdős min overlap (`0.380876`), AC1/AC2, GPUMode TriMul (`1161 µs` H100), AHC039 (`567,062`), single-cell denoising (`0.71`). | Requires cloud 120B RL training infrastructure; weight updates are non-transferable and costly. | **Adapt** `PUCT` max-value archive selection (zero GPU cost). **Replace** 120B RL with local inference-only adaptation (`Arm B` / `C` / `D`). |
| **PACEvolve++** ([`arXiv:2605.07039`](https://arxiv.org/abs/2605.07039), Yan et al., Oct 2026) | Decouples a **trainable strategic advisor** (hypothesis generation, novelty assessment, selection) from a **strong frozen frontier coder**. Phase-adaptive RL: raw group-relative (`R_i − R̄` + DAPO clip-higher) early → `PKPO`/`SLOO_{k−1}` frontier-contribution late. | Outperforms static and non-phase-adaptive RL on expert-parallel load balancing, sequential rec, and protein fitness extrapolation; prevents entropy collapse & late gradient spikes. | Assumes access to a frontier cloud implementation model and online RL advisor updates. | **Adapt** advisor/coder role separation & phase-aware search framing. **Replace** frontier coder + RL advisor with local multi-LoRA specialist roles. |
| **Guidance-TTT** ([`arXiv:2610.06269`](https://arxiv.org/abs/2610.06269), Jiang, Qu et al., Oct 2026) | Trains compact `Qwen3-8B`/`14B` guidance LoRA (`r=32`, **30 updates × `B=8` × `K=16` = 3,840 rollouts**) in natural-language "thought space" using compact `(S_sol, S_Δ, R_p)` summaries + `PUCT`, while frozen `GLM-5.2` / `gpt-oss-120b` executes exact parent edits. | Polyomino `91.89` (vs `89.40` CORAL), Lasso `1.40×` faster, AHC058 `850.08M`, TriMul `1129 µs`. On Polyomino w/ `gpt-oss-120b` executor: **~58% cheaper** than training 120B (`83.19` vs `83.72`). | Still requires frozen frontier executor + 8B/14B RL training loop (gradients + optimizer state). | **Adapt** compact `(S_sol, S_Δ)` summaries + `PUCT` + role split. **Replace** 120B executor & RL loop with local shared-base Cartridges. |
| **HarnessTTT** ([`arXiv:2610.17370`](https://arxiv.org/abs/2610.17370), Ma et al., Oct 2026) | Keeps executor **frozen** (`Qwen3.5-9B` / `27B`) and trains a proposer LoRA (`RLOO` + gap-normalized reward + max-sharpening + leak-checking critic) to emit complete executable harnesses (system prompts, skills, Python tools, middleware, controls). | Lifted frozen `Qwen3.5-9B` circle packing `1.17 → 2.64`; beat `Finch-9B` on all tasks (up to `+91.7%`); learned harnesses transfer weak-to-strong to `GPT-5.5` (matching/beating SOTA on 9/14 tasks, Erdős `0.380919`, TriMul `1,094.8 µs`). | Proposer RL still takes heavy rollout/training compute (`validate_harness` + critic infrastructure). | **Adapt** inspectable harness/skill/tool packages & leak-checking critic for frozen 8B/9B local models. **Replace** RL proposer with lightweight memory/harness evolution. |
| **Model Swarms** ([`arXiv:2410.11163`](https://arxiv.org/abs/2410.11163), Feng et al., ICML 2025) | Gradient-free **PSO collaborative search** in weight space across a pool of LoRA/expert checkpoints guided by scalar utility (~200 validation examples). **Outputs one adapted model `g`.** | Beats 12 merging baselines by up to **+21.0%** across single/multi-task, reward modeling, and preference alignment; weak-to-strong transitions. | Offline multi-particle evaluation over a fixed validation set; does not deploy communicating role specialists. | **Simplify/Adapt** into bounded Level-A recipe mutations hot-swapped through one shared-base `Cartridge Proxy` + `Canary Gate` (`Arms C & D`). |
| **ESRL (Continual TTL with Evolution Strategies)** ([`arXiv:2610.24137`](https://arxiv.org/abs/2610.24137), Hao et al., Oct 2026) | Seed-reproducible isotropic perturbations `θ_k = θ_anc + σε_k` around block-wise anchor (refreshed every `B` prompts), majority-vote pseudo-labels, advantage-weighted gradient student update + k3 KL penalty (`Qwen3-0.6B/4B/8B`, `Llama-3.2-3B`). | `+31.7%` relative vs base, `+16.6%` vs strongest TTA baseline (single-task); up to `+90%` better final retention in sequential continual learning (`MATH-500 → MMLU → MedQA`). | Still performs gradient student updates and relies on unlabeled majority-vote consensus (not verified continuous optimization). | **Adapt** seed-reproducible lightweight perturbation storage & block-wise anchor stabilization. **Replace** majority-vote gradient updates. |
| **TTT-Consolidate** ([`arXiv:2611.02104`](https://arxiv.org/abs/2611.02104), Wu et al., NeurIPS 2026) | Bi-level meta-learned LoRA aggregator (`Qwen3-1.7B` / `4B`): inner-loop NLL gradient steps consolidate multi-agent reasoning traces into LoRA weights; outer loop meta-trained via SFT (frontier CoTs) or `GRPO-MAML` on `12,810` `OpenParallelThinking` problems. | `+20 pp` avg over aggregation baselines under matched compute/runtime; **`+22.6 pp` (1.7B) / `+10.6 pp` (4B)** when *all* 8 input traces are incorrect (`None` tier). | Requires large frontier-distilled meta-training corpus + per-query test-time backprop/unrolling. | **Replace** heavy bi-level meta-training & test-time gradients with distilled external memory (`Arm B` / `TTME`) to stay zero-backprop & local. |
| **Test-Time Memory Evolution (`TTME`)** ([`arXiv:2610.32046`](https://arxiv.org/abs/2610.32046), Liu et al., Oct 2026; [`github.com/yepengliu/TTME`](https://github.com/yepengliu/TTME)) | **100% frozen weights, zero backprop.** Every `K` steps, same local model (`Qwen3-8B`, `Distill-Qwen3-8B`, `gpt-oss-120b`) updates **Guideline Memory `L_t`** (shared operational lessons, recurrence+recency cap) & **Strategy Memory `S_t`** (algorithmic ideas extracted from improving parent→child diffs `D^+_t`, merged into strategy families, sequentially selected & adapted, `α=1/2` direct + `1−α` guided). | **Beat `TTT-Discover` and `ThetaEvolve` on ALL 5 math tasks** (e.g. `Qwen3-8B`: Erdős `0.380927` vs `0.380932`, AC1 `1.504329` vs `1.50525`, AC2 `0.949248` vs `0.9472`). **Cut FLOPs 82.8–84.6%** (`4.15–5.69` vs `26.21–33.09` EFLOPs) and **runtime 47.7–58.4%**. Adding TTT *on top of* TTME *hurt* both AC2 and Erdős (Table 4). | Tested on 5 math construction tasks with paper-reported TTT baselines (not yet tested with role-specialized local teams or `AHC071`). | **Reproduce directly as `Q4 Arm B`.** Highest utility-per-FLOP / zero-backprop blueprint across both workstations and scaled private deployments. |

### B. Weight-Space Foundations, Merging, Bandits & Multi-Agent Scaling

| Work & Source | Method, Controls & Key Results | Overlap & Action for `wsp-workbench` |
| :--- | :--- | :--- |
| **Cai et al.** (ICLR 2026; OpenReview [`SdHmA6BYVJ`](https://openreview.net/forum?id=SdHmA6BYVJ) / [`arXiv:2510.00553`](https://arxiv.org/abs/2510.00553), *AlphaRL*) | SVD of full-parameter RL updates `ΔW` across 13 LLMs (7B–32B), 10 algos (PPO/RLOO/GRPO/DAPO vs SFT/off-policy DIST). Rank-1 subspace recovers **99.17%** of RL reasoning gains; evolves linearly (`R²=0.914`); minimal embedding shift. *No spectrum-matched random controls.* | Heavy overlap with `Q1` single-donor RL SVD. Keep our 3-seed QR+SVD spectrum-matched random controls, `bf16` ULP snapping fix, and abstention checks as **replication + engineering validation**. |
| **Cai et al.** (May 2026; [`arXiv:2605.11739`](https://arxiv.org/abs/2605.11739), *Learning to Foresee / EffOPD*) | Pure OPD (`D_KL(π_θ ‖ π_T)` on student rollouts, pattern-aligned same-family RL teacher, 1.5B–32B) vs RL. Pure OPD is **more spectrally concentrated & lower effective rank than RL** (8B: Spectral/Frob **36.8% vs 32.7%**, Effective Rank **2341 vs 2754**, Top-1% norm **94.7% vs 88.5%**, embed cosine sim **0.9752 vs 0.9421**). | **Refutes our premature OPD closure.** Historical `Nanbeige` pairs were off-policy KD / 512K continued pretraining + RL. Reopen pure-OPD donor check as **`Test O1`**. |
| **Li et al.** (2026; [`arXiv:2604.13016`](https://arxiv.org/abs/2604.13016), *Rethinking OPD*) | Pure OPD succeeds iff (i) student/teacher share compatible thinking patterns (high top-k overlap) and (ii) teacher brings novel capability beyond student training. | Supplies donor-screening preconditions for `Test O1`. |
| **Task Arithmetic, TIES, DARE & LoRD** ([`2212.04089`](https://arxiv.org/abs/2212.04089), [`2306.01708`](https://arxiv.org/abs/2306.01708), [`2311.03099`](https://arxiv.org/abs/2311.03099), [`LoRD`](https://github.com/thomasgauthier/LoRD)) | Task vectors, trim/sign-election merging, Bernoulli sparsification, post-hoc SVD extraction to PEFT LoRA. | Standard engineering packaging foundation for zero-training Cartridges. |
| **RL's Razor, Subnetworks & LoRA Without Regret** ([`2509.04259`](https://arxiv.org/abs/2509.04259), [`2505.11711`](https://arxiv.org/abs/2505.11711), Thinking Machines 2025) | On-policy RL yields KL-minimal updates (less forgetting than SFT); RL updates small subnetworks; rank-1 all-linear LoRA matches FullFT in RLVR. | Explains why compact pure-RL Cartridges preserve base capabilities. |
| **Steering Out of the Loop** ([`arXiv:2611.38097`](https://arxiv.org/abs/2611.38097)) | Disabling thinking recovered most of a reproduced weight-editing gain under tight token caps. | Confirms termination/looping confound rule: evaluate reasoning at unchoked native context. |
| **Evolutionary Model Merge** (Akiba et al., [`arXiv:2403.13187`](https://arxiv.org/abs/2403.13187)) | CMA-ES / NSGA-II over layer-wise TIES-DARE merging & layer stacking. | Overlaps `Q1` multi-donor distillery; our extension adds singular-band slicing, opposing depth ramps, Stage-2 sampling rerank & OOD guardrail cliffs. |
| **Transformer² & Arrow / LoRAHub** ([`2501.06252`](https://arxiv.org/abs/2501.06252), [`2405.11157`](https://arxiv.org/abs/2405.11157), [`2307.13269`](https://arxiv.org/abs/2307.13269)) | SVF RL-trained scaling vectors + two-pass dispatch; zero-shot SVD token/layer routing (`Arrow`); few-shot LoRA linear combination (`LoRAHub`). | Key single-model adapter-routing comparators when evaluating multi-agent Cartridge teams (`Q2`). |
| **EvoTune, TTRL & SEAL** ([`2504.05108`](https://arxiv.org/abs/2504.05108), [`2504.16084`](https://arxiv.org/abs/2504.16084), [`2506.10943`](https://arxiv.org/abs/2506.10943)) | Interleaved FunSearch + gradient DPO (*EvoTune*); majority-vote test-time RL (*TTRL*); outer RL + inner SFT self-edits (*SEAL*). | Gradient-based online weight-adaptation baselines; higher infrastructure and training complexity than zero-backprop alternatives. |
| **AlphaEvolve, ShinkaEvolve, DGM, GEPA & LLM-OpBench** ([`2506.13131`](https://arxiv.org/abs/2506.13131), [`2509.19349`](https://arxiv.org/abs/2509.19349), [`2505.22954`](https://arxiv.org/abs/2505.22954), [`2507.19457`](https://arxiv.org/abs/2507.19457), [`2612.11438`](https://arxiv.org/abs/2612.11438)) | *ShinkaEvolve* solves `circle_packing_n26` in 150 samples w/ `UCB1` LLM ensemble selection; *LLM-OpBench* uses `SW-UCB-L` Adaptive Operator Selection in LLaMEA (adjacent to Hyper-Heuristics, DAC, PBT). | Supports retiring `circle_packing_n26` (`Q3`) and adds an optional low-cost `SW-UCB` switching baseline if testing fixed-pool selection. |
| **More Agents, MAST & Science of Scaling Agent Systems** ([`2402.05120`](https://arxiv.org/abs/2402.05120), [`2503.13657`](https://arxiv.org/abs/2503.13657), Kim et al. [`2512.08296`](https://arxiv.org/abs/2512.08296)) | 260 controlled configs, 6 agentic benchmarks, 5 topologies: **`+80.8%`** on decomposable tasks under centralized verification; **`−39%` to `−70%`** on sequential planning; negative returns past ~45% solo baseline; tool-coordination tax `β=−0.096`; error amplification `17.2×` (indep) vs `4.4×` (centralized). | Explains `Q2` math-voting nulls & frames `Q5` Test D decomposability + competence-floor scaling. |

---

## 2. Experiment-by-Experiment Classification (`Q1`–`Q5`) & OPD Correction

Taxonomy: **`replication`**, **`engineering_validation`**, **`extension`**, **`potentially_novel`**, **`redundant`**.

| Question / Experiment | Classification | Incremental Knowledge / Caveats | Recommendation |
| :--- | :--- | :--- | :--- |
| **`Q1` — Single-donor RL SVD** (`simplerl`, `gguk2on`, `nemotron-orch`, `DeepSeek-Prover`) | `replication` + `engineering_validation` | 3-seed QR+SVD spectrum-matched random controls, `bf16` ULP snapping fix, tool-token reduction (`−36.2%`), OOD abstention regressions (`1/16`), truncation accounting. | **Consolidate** (verified product recipes; only extract new Cartridges for new base models/domains). |
| **`Q1` — Multi-donor distillery** (`oe-tapered-safe-r16`, `balanced-seed-r4`) | `extension` + `engineering_validation` | Singular-band slicing + opposing depth ramps inside one 35 MB PEFT LoRA, guarded by Stage-2 sampling rerank & OOD cliffs. | **Consolidate** (reuse as compiler infrastructure inside `Q4`). |
| **`Q1` — Historical `Nanbeige` KD/OPD check** (`2510→2511`, `4.2→4.3`) | `engineering_validation` (**OPD conclusion retracted**) | **Observation preserved:** grafting failed from `9.9%–45.1%` embedding/`lm_head` ABI shift (`full_proj2d` `−5.19 pp`, `p=0.0017`). **Interpretation retracted:** mixed off-policy KD / 512K continued pretraining + RL — *never* pure OPD. | **Continue narrowly (`Test O1`)** on a clean pure-OPD donor. |
| **`Q2` — Static math-voting teams** (`arm_i`, `arm_j`, `smallmath_n20`) | `replication` (further runs `redundant`) | Null/negative evidence: communication tied `parallel-iter` (`12/20`); mixed Cartridges did not beat homogeneous `OE-R16`. | **Retire** static math-voting sweeps. |
| **`Q2` — Role-differentiated multi-Cartridge Swarm** (`Test A` / `Test E`) | `potentially_novel` / `extension` | Distinct zero-training Cartridges per collaborating role vs. role-shuffled `C'` **and** single-model merged/routed baseline on a decomposable task. | **Consolidate into `Test E`**. |
| **`Q3` — `circle_packing_n26` static Cartridge** (`6K` ON/OFF, `32K seed_3001_base`) | `engineering_validation` (confound elimination); expansion `redundant` | `32K seed_3001_base` (`run-q3-cp-think32k-e21de6a3`) completed with **`0/12` truncations** (`0.6464` best score), confirming the `6K` `72/72` control-truncation confound. Task itself is saturated in literature (`ShinkaEvolve`). | **Retired** (no 18-run campaign). |
| **`Q4` — Product Adaptation Strategy Comparison** (Arms **A / B / C / D**) | **`engineering_validation` + `potentially_novel`** | Tests whether gradient-free role-specific weight adaptation (**C/D**) beats **both** frozen specialists (**A**) **and** TTME-style evolving external memory (**B**) under strictly equal total compute (experimental control) on privately controlled infrastructure. | **Continue — Primary Product Decision (`Q4` 4-arm)**. |
| **`Q5` — Test D: Structured LWE Recovery** (`3B` & `30B`, prompt-only) | `engineering_validation` + `extension` | Local corroboration of decomposability + competence floor (`30B`: `43→55→86/200`; `3B`: `0/200`). **Caveat:** wall-clock matched (30 min), *not* token-matched (`swarm_12` used **13.6×** more tokens than `solo_1`). | **Closed**; defer Cartridge/tool LWE follow-ups. |
| **`Q5` — Test C1 (C99) & Test C2 (Lean4)** | `engineering_validation` | Legitimate product showcase & private-deployment portability validation per `CHARTER.md` — not novel ML claims. | **Defer** until `P0–P2` settle `OPD` & `Q4` default workflow. |

### OPD Reopening: Observation vs. Interpretation

| Metric | Historical `Nanbeige 2510→2511` | Historical `Nanbeige 4.2→4.3` | Pure OPD ([Cai et al. `2605.11739`](https://arxiv.org/abs/2605.11739)) |
| :--- | :--- | :--- | :--- |
| **Actual Regime** | Off-policy Teacher KD + RL | 512K continued pretrain + 33B OPD + RL | Pure `D_KL(π_θ ‖ π_T)` on student rollouts, pattern-aligned teacher |
| **`mean_rel_fro`** | `9.04%` | `40.54%` | Lower than matched pure RL |
| **`embed_rel_fro` / `lm_head`** | `9.86%` / `10.84%` | `45.08%` / `45.51%` | Cosine sim **0.9752** vs 0.9421 (RL) on 8B |
| **Spectral Concentration** | `stable_rank = 282.90` | `stable_rank = 423.21` | Top-1% norm **94.7%** vs 88.5% (RL) on 8B |
| **Valid Causal Takeaway** | ABI shift broke grafting | Mixed pretraining cannot isolate OPD | **Untested locally** — motivates `Test O1` |

---

## 3. Code-Verified Private Deployment & Accessibility Audit

Audited directly against `pyproject.toml`, `src/wsp_workbench/cli.py`, `weights/`, `serving/proxy.py`, `telemetry.py`, `compose.yaml`, `Dockerfile.sandbox`, and `runtime/sandboxes/docker.py`:

**Verified Strong Today:**
- Core wheel (`wsp-workbench`) has **only 4 lightweight runtime dependencies** (`httpx`, `pydantic`, `pyyaml`, `typer`).
- `CartridgeProxyServer` and scaffold defaults point to loopback `http://localhost:8000/v1` and support local filesystem LoRA paths.
- `TelemetryExporter` emits **zero** outbound telemetry unless `--otel-endpoint` or `OTEL_EXPORTER_OTLP_ENDPOINT` is explicitly configured.
- `serving/proxy.py` restricts GitHub downloads via `_StrictGitHubRedirectHandler` and supports tokenless local dirs.

**4 Verified Gaps to Close (`P0` Implementation Priorities):**
1. **Cloud endpoint default in CLI:** `src/wsp_workbench/cli.py:1042–1044` defaults `model="gpt-4o-mini"`, `base_url="https://api.openai.com/v1"`, `api_key_env="OPENAI_API_KEY"`. Change default to local loopback (`http://localhost:8000/v1`) so zero commands accidentally hit external APIs.
2. **Air-gapped optional installs:** `pyproject.toml:51–56` pins `[evolve]` (`openevolve`) and `[legion]` (`legion`) via `git+https://github.com/...`. Document and verify an offline wheelhouse / local mirror install path for air-gapped private organizations.
3. **No global fail-closed offline kill-switch:** `weights/core.py:98–104` (`snapshot_download`), `weights/catalog.py:91` (`raw.githubusercontent.com`), and `serving/proxy.py:101,567` (`api.github.com` / `huggingface_hub`) can initiate outbound HTTPS calls if a local path is absent or remote URI is referenced. Add a strict `--offline` / `WSP_OFFLINE=1` mode failing closed on any non-loopback egress.
4. **Default Docker sandbox networking:** `src/wsp_workbench/runtime/sandboxes/docker.py:66` defaults `network: str = "bridge"` (adding `--add-host host.docker.internal:host-gateway`). Verify and default untrusted candidate execution to `network="none"` (with explicit opt-in only where needed, e.g., auth proxy host bridge).

---

## 4. Q4 Implementation Gap Analysis & Proposed 4-Arm Preregistration

### Product Engineering Question
> **Which adaptation strategy delivers the greatest practical benefit on privately controlled infrastructure relative to its computational cost and operational complexity?**

### Reuse vs. Minimal Implementation Gaps
- **Reuse existing `wsp-workbench` primitives (no new frameworks):** `CartridgeProxyServer`, `ManagedProxy`, `LiveRecipeSteward`, `MutationBounds`, `RunSession`, `experiments/run_ensemble_eval.py`.
- **4 minimal additions needed before launching Q4:**
  1. **Arm B external memory (`TTME`-style, ~150 lines in `experiments/`):** `Guideline Memory` (`L_t`: recurrence+recency-pruned operational lessons) + `Strategy Memory` (`S_t`: algorithmic ideas extracted from improving parent→child diffs `D^+_t`, merged into strategy families, sequentially selected & adapted per parent, `α=1/2` direct + `1−α` guided), executed by the *same local model* every `K` steps with every token/ms metered.
  2. **Unified equal-compute budget & reinvestment controller:** Meters *all* inference, memory distillation/selection, proposal generation, LoRA compile/load, `Canary Gate`, rollback, and evaluator calls. Cheaper arms (`A`, `B`) automatically reinvest saved compute into additional search iterations up to the exact shared budget ceiling.
  3. **Arm C matched-opportunity random proposer:** Shares identical proposal schedule, trigger points, and `MutationBounds` with Arm D — randomizing proposal choice only, **matching proposal opportunities, never accepted swaps**.
  4. **Resource & complexity telemetry:** Log peak VRAM/RAM, wall-clock time, time/tokens to first valid solution, candidate validity rate, variance across seeds, adaptation overhead %, and operational complexity (moving parts / extra processes / required artifacts).

### Four-Arm Preregistered Comparison Design

| Arm | Configuration | Role in Comparison |
| :-: | :--- | :--- |
| **A** | **Frozen specialist ensemble** (ordinary search history only) | Baseline; reinvests all saved adaptation compute into search. |
| **B** | **Frozen specialists + evolving external memory (`TTME`-style)** | Tests zero-weight-change memory evolution (`L_t` + `S_t`) against `A`, `C`, and `D`. |
| **C** | **Randomized weight proposals + Canary Gate** | Tests canary-gated exploration in weight space vs `A` (**Hypothesis A**) & control for `D`. |
| **D** | **Telemetry-guided weight proposals + Canary Gate** (`Live Steward`) | Tests telemetry guidance vs `C` (**Hypothesis B**, independent of A) and overall vs `A` & `B`. |

- **Matched Controls:** Identical initial base checkpoint (`Qwen/Qwen3-8B`), initial specialist Cartridges (`gguk2on-math-r16` + `nemotron-orch-r16`), role definitions, ordinary search history, task inputs, evaluator, decoding (`context_window=32768`, `max_tokens=16384`, thinking ON, `T=0.6`, `top_p=0.95`), and paired seeds (**`N=6` pairs**, 24 total arm-runs).
- **Locked Benchmark Fallback Order (deterministic, no post-hoc selection):**
  1. Primary: **`AHC071`** (*Brick Cover*, post-cutoff `2026-09-13`, deterministic continuous score, pending PR #41 fixes + Phase 0 qualification).
  2. Fallback #1 (only if `AHC071` fails Phase 0): **`AHC044`** (calibration).
  3. Fallback #2 (only if `AHC044` also fails Phase 0): **`Erdős` min-overlap** (where `Qwen3-8B` competence is already confirmed in [`arXiv:2610.32046`](https://arxiv.org/abs/2610.32046)).
  - **`AHC073`** stays strictly frozen untouched for final confirmation.
- **Strict Selection / Holdout Separation:** During search, arms select their single best candidate **exclusively on development/public inputs** (`public = 0..9` seeds for AHC). Once the compute budget closes, that **single frozen winner per arm is evaluated exactly ONCE on unseen held-out inputs** (`held_out = 10..39`). No taking `max` across held-out evaluations.
- **Primary Outcome:** Frozen winner's verified held-out score at the shared fixed total compute budget (every cheaper arm reinvests saved compute up to the exact same ceiling).
- **Secondary Outcomes:** Score vs. cumulative compute AUC (dev inputs), **compute-to-target** (separately measured cumulative compute on dev trajectory to first match Arm A's median final dev score; diagnostic only, *not* an alternative primary adoption trigger), time/tokens to first valid solution, candidate validity rate, cross-seed variance, adaptation overhead share (%), peak VRAM/RAM, operational complexity.
- **Statistical Methodology & Power Honesty:** For `N=6` paired seeds, enumerate **all `2^6 = 64` sign assignments directly** (exact paired sign-flip permutation test, no Monte Carlo noise; minimum achievable two-sided `p = 2/64 = 0.03125`, so at nominal `α = 0.05` two-sided only unanimous `6/6` same-sign pairs reject). **Explicit multiplicity note:** `N=6` **cannot** support family-wise error-rate (FWER) splitting across even two two-sided contrasts (`0.05/2 = 0.025 < 0.03125`). Therefore, the three independent claims (`B vs A`, `D vs A` with `C vs A` sensitivity, and independent `D vs C` per `CHARTER.md`) are reported at **nominal unadjusted two-sided `α = 0.05` per standalone contrast** (no FWER control claimed at `N=6`), alongside descriptive 95% paired bootstrap CIs. Formal 3-way Holm-Bonferroni confirmation requires at least **`N ≥ 7` paired seeds** (`2^7 = 128`, min two-sided `p = 2/128 = 0.015625 < 0.05/3`); lock **`N = 8`** conservatively (`2^8 = 256`, min two-sided `p = 0.0078125`) before examining results if FWER-controlled confirmation is requested. Report positive, negative, and null results verbatim.
- **Exhaustive Hardware-Agnostic Product Default Rule (fixed-budget primary endpoint, zero undecided cases):**
  - Let `gt(x, y, m)` denote **strictly positive threshold clearance**: `x > y` AND `x ≥ (1 + m) × y` (handles `y = 0` cleanly: requires `x > 0`, so `A=B=C=D=0` never promotes `C`).
  1. Define best non-weight-adaptation baseline **`M* = B`** if `gt(B, A, 0.03)`, else **`M* = A`**.
  2. Define best weight-adaptation arm **`W* = D`** if `D > C`, else **`C`** (`C` on ties, favoring the simpler non-guided proposer).
  3. **Adopt `W*`** if and only if **`gt(W*, A, 0.03)` AND `gt(W*, B, 0.05)`**.
  4. **Otherwise, adopt `M*`** (`A=B=C=D=0 → A`; `A=100, B=102, C=104, D=104 → A`; `A=100, B=105, C=108, D=108 → B`; `A=100, B=102, C=108, D=108 → C`; `A=100, B=80, C=104, D=104 → C`; `A=100, B=105, C=111, D=112 → D`).
  - **Equivalence reporting (secondary only, zero-denominator safe):** Use the paired bootstrap **ratio-of-means** estimator `(mean(arm1*) − mean(arm2*)) / mean(arm2*)`. If `mean(arm2) == 0` **or any bootstrap replicate has `mean(arm2*) == 0`**, report the **absolute** difference with its paired 95% bootstrap CI and label relative equivalence **`undefined_zero_denominator`** (never silently drop replicates or divide by zero). Otherwise, two arms are labeled practically equivalent *only* if the paired 95% bootstrap CI lies wholly inside `[-2.0%, +2.0%]`.
- **Deployment Profile Characterization (Diagnostic, Non-Gating):** Measure and report peak VRAM/RAM, throughput, concurrency scaling, latency, and wall-clock time across representative operator-configured deployment profiles (individual workstation, multi-GPU research server, distributed enterprise cluster) so operators can size their own deployments without arbitrary product caps or hardware eligibility gates.
- **Fail-Fast Stopping Conditions:** Abort immediately (fix & restart) on any evaluator error, parity mismatch, broken memory/proxy swap, or asymmetric budget accounting bug.

### Estimated Compute Budget (Before Launching Substantial Campaigns)

| Stage | Scope | Est. GPU-Hours | Purpose |
| :--- | :--- | :---: | :--- |
| **`P0`** | Private-deployment PR + PR #41 harness fixes | `0.0` (CPU only) | Close offline/egress/default gaps & independent Rust parity |
| **`P1` (`Test O1`)** | Pure-OPD donor spectral census + 1 Cartridge vs RL & random control | `1.5–2.0` | Resolve retracted OPD claim & screen donor supply |
| **`P2` — Phase 0** | `AHC071` Qualification Gate (`5 × 10 min`, Base solo) | `~0.9` | Confirm competence & ≥20% headroom |
| **`P2` — Pilot** | `Q4` `N=1` 4-arm feasibility pilot (`4 × ~40 min`) | `2.5–3.0` | Verify compute accounting, reinvestment, swap rollback, zero bugs |
| **`P2` — Cohort** | `Q4` `N=6` preregistered 4-arm cohort (`24 × ~45 min`) | `~18.0` | Paired decision on `A` vs `B` vs `C` vs `D` |
| **`P2` — Deployment Characterization** | Optional operator-configured multi-profile VRAM/RAM, throughput & latency checks (non-gating diagnostics) | *As configured* | Document scaling across workstation, multi-GPU, and distributed profiles |
| **Total (core `P1 + P2`)** | Full `P1 + P2` decision wave (parallelized across available compute slices) | **`~23–24 GPU-hr`** | Complete product-default & OPD decision package |

---

## 5. Standing Prior-Art & Decision-Impact Gate

Before opening any new experimental branch or committing substantial compute:
1. **What is already known** from primary literature and prior ledger runs (separating observations from interpretations).
2. **What specifically remains unknown.**
3. **Why this experiment is necessary** (explicitly classified as `replication`, `engineering_validation`, `extension`, or `potentially_novel` — established techniques are valid implementation opportunities).
4. **What result would materially change** our engineering decisions or scientific understanding (`continue`, `reconsider`, `stop`, or default-workflow choice).
