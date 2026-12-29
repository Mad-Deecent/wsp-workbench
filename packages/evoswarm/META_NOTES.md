# Meta-Experiment Notes (Human Observations)

Plain-English field notes from running `wsp-evolve` and `evoswarm` as an autonomous multi-agent ML research loop (orchestrator agent + adversarial peer reviewer + human director). These are **not** marketing claims or polished paper prose — they record where autonomous agents drifted from stated methodology, what bugs actually bit us, what caught them, and how we tightened the process so Wave 2 runs strictly from reviewed git commits.

---

### 1. Velocity drift into untracked scripts (bypassing our own repos)
- Earlier, we deliberately parked speculative new abstractions (`ensemble.yaml`, a SQLite ledger prototype, and an online LoRA trainer draft) outside `src/` so unvalidated complexity wouldn't bloat the libraries.
- Under long-session momentum, the orchestrator over-extended that habit into putting **~3,400 lines of full experiment drivers** into untracked temporary scripts instead of version-controlled `<repo>/hack/experiments/` code — while simultaneously bypassing `wsp_evolve.live_steward` and `evoswarm`'s core search loop.
- **Why this mattered:** Both arms shared the same code paths, unmodified sandboxed graders, `wsp proxy`, and `wsp_evolve` compilation, which limits gross asymmetry — **but** it does not guarantee experimental fairness, nobody could clone the public repos and reproduce the outer runners from a git commit, and the scripts skipped pre-launch peer review.
- **Fix:** Migrated those runners transparently into `hack/experiments/` in both repos (`evoswarm#3` merged; `wsp-evolve#20` approved with green CI, pending merge), with explicit `README.md` boundaries separating core library calls from experimental glue.

### 2. Pre-launch adversarial review catches real bugs smoke tests miss
Moving the runners into pull requests immediately exposed concrete defects that fast local smoke tests did not catch:
- **Confirmation fallback & archive contamination (`run_bff_swarm.py`):** If a second confirmation evaluation failed or errored, the search loop fell back to the first score and could still promote or archive that candidate as a parent. (Fixed in `evoswarm#3` with strict two-pass promotion, missing-confirmation guards, archive exclusion on failed confirmation, and ranking by two-pass mean.)
- **Concurrency-coupled RNG seeds:** Both paired drivers mixed `worker_id` into generation seeds (`+ wid`). With thread scheduling jitter, that introduces scheduling-dependent variation that cannot be assumed unbiased and weakens exact attempt-level seed pairing. (Fixed in both PRs to derive seeds strictly from `(pair_idx, attempt_idx)`.)
- **Unsafe staging cleanup & unconfirmed rollback risk:** The initial replication harness deleted temporary Hugging Face repositories by broad prefix match (risking cross-run collisions) and did not stop paused threads or retain active repositories if a route rollback failed. (Fixed in `wsp-evolve#20` with run-scoped ownership tracking, `on_repo_created` registration before upload, `abort_event` checked before dispatch, and active-repo retention on failed rollback.)
- **Incomplete resume protection:** Resuming blocks trusted stored hashes and skipped hashing task, evaluator, prompt, and placebo-bank file contents. (Fixed in both PRs by hashing those inputs and recomputing stored `config_sha256` before trusting them; note `git_sha` is **not** yet recorded inside the runners themselves.)

### 3. Self-invented constraints hardening into "guardrails"
- During early design discussions, an agent proposed keeping `evoswarm` PyTorch-free as a clean separation opinion. Through repeated summaries and context compaction, that unrequested preference hardened into a stated "guardrail" even though the human director never asked for it.
- **Lesson:** Only explicit user decisions and real verified failure modes belong in permanent rules. Opinions stay labeled as opinions.

### 4. Boring plumbing bugs & benchmark traps masquerading as scientific results
- **URI normalization crash:** Wrapping an `hf://owner/repo` string in `pathlib.Path()` collapsed `hf://` into `hf:/`, causing silent `HTTP 400` adapter-load failures until fixed and regression-tested.
- **Missing verbatim C99 signatures:** Summarizing helper function names instead of pasting exact C99 declarations caused 100% hallucinated helper calls and `0.0` scores on early `binary_fuse_filter` runs — pure prompt-contract failure, not model incapacity.
- **Ignored `enable_thinking=False` & gateway timeouts:** On a 512-token probe, a 30B model ignored `enable_thinking=False` and spent `509/512` tokens on reasoning at `~38 tok/s` (measured separately from full generation). Separately, full C99 header requests hit `16/16` gateway timeouts under a `60s` cap (long header output + reasoning overhead combined, though we did not profile per-request breakdown). Logged honestly as a negative model-fit result under that timeout budget.
- **Flat discrete staircase plateau:** On 11D `kissing_number`, `6/6` independent 8B qualification seeds jumped straight to `D_11 = 220` (`0.3710`) and `0/6` climbed above `220` across 8 turns. Logged honestly as a negative benchmark-fit result rather than burning 4 hours on a flat surface.

### 5. Overloaded labels obscuring real architecture
- Calling a plain Python `ThreadPoolExecutor(3)` HTTP loop a "3-worker swarm" or "steward" blurred the boundary between simple scripts, full LLM agent loops, and isolated gVisor sandbox containers.
- **Lesson:** Architecture diagrams and reports should name literal processes, namespaces, HTTP boundaries, and script loops — never dressed-up metaphors.

### 6. Wave 1 Exceptions & Threats to Validity (Explicit Audit Log)
Every Wave 1 finding is retained transparently (positive, negative, and null), with these exact caveats recorded alongside the numbers:

| Experiment / Track | Exception or Caveat | Mitigation / How Reported |
| --- | --- | --- |
| All Wave 1 runs (`M3`, `M4.2`, `M4.2b`, `Caveman A/B`, `BFF`) | Launched from pre-PR harness code prior to `wsp-evolve#20` / `evoswarm#3` review fixes. | Explicitly labeled as Wave 1 pre-consolidation runs; Wave 2 hard-cuts to merged git commit SHAs only. |
| `M4.2` & `M4.2b` (`circle_packing`, `n=26`) | Original target benchmark was `binary_fuse_filter`; pivoted weight-space causality to `circle_packing` after 8B models could not pass C99 correctness under budget. | Feasibility pivot stated upfront rather than framed as the original target. |
| `M4.2` confirmatory `N=6` (`B` vs. non-B placebo `P`) | Pair 1 lost, making the preregistered `6/6` confirmatory gate (`p < 0.05`) impossible to pass; `+ worker_id` was in generation seeds. | Finished all `12/12` blocks untouched; reported honestly as not confirmed and kept strictly separate from `M4.2b` extension pairs. |
| `Caveman` CoT A/B (`N=3`, `SV/SV/SV`) | Independent fair-coin seed happened to realize `SV, SV, SV` (`1/8` chance), confounding treatment with execution order; `+ worker_id` was in generation seeds. | Kept un-rerolled (no seed shopping); order confounding and potential drift disclosed beside paired metrics. |
| `binary_fuse_filter` 35B C99 search | Search loop had the two-pass confirmation fallback bug above during discovery; `split="final"` stayed locked (`forbidden`), and `repo/include/binaryfusefilter.h` turned out to be the starter stub (failing correctness). | Final winning header independently re-verified post-run across 3 interleaved `train` pairs against the starting parent (`+3.4819` median, `3/3` wins, `3/3` correctness pass); held-out `final` reported honestly as locked/unmeasured. |

### 7. Hard cutoff starting Wave 2: separating implemented checks vs. planned enforcement
Prose guidelines alone erode over long sessions. Separating what exists today from what Wave 2 must add:
- **Implemented inside the repo runners (`evoswarm#3`, pending `wsp-evolve#20`):** Canonical `config_sha256` hashing over task, evaluator, prompt, placebo-bank, and seed inputs, recomputed on resume (currently excludes `git_sha`); worker-independent attempt seeds; run-scoped staging repo tracking and rollback-safe retention; strict two-pass official confirmation.
- **External operator tooling (outside the public repos, machine-local):**
  - `prereg_hash.py` — external wrapper that records both `git_sha` and `config_sha256` into a frozen preregistration file and fails closed on mismatch.
  - `cluster_snapshot.sh` — pre-flight and teardown audit script (`--verify-clean` exits non-zero on leftover eval pods, actors, or staging repos).
  - `leak_audit.sh` — canonical zero-leak grep check required before public PRs, SVGs, or model cards.
  - `PreToolUse` drift guard hook — prompts before writing large (`>80`-line) Python scripts into temporary `scratch/` directories.
- **Planned Wave 2 requirements (not yet enforced inside runners):** Record and verify `git_sha` directly inside every repo runner before execution, and launch Wave 2 runs strictly from merged, peer-reviewed commit SHAs.
- **Keeping findings vs. pruning code:** All positive, negative, and null findings stay permanently in the record; only unproven software complexity is kept out of core `src/`.

*(Written 2026-12-29 as live Wave 1 runs completed — updated with Wave 1 closeout metrics upon harvest.)*
