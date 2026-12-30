# Swarms, Ensembles & Resumable Run Sessions

`wsp-workbench` separates **who is on the team**, **how the team executes**, and **how interrupted runs recover**. A declarative **Swarm** (`wsp-swarm/v1`) owns one or more **Ensembles** (`wsp-ensemble/v1`) on a single frozen **Base Checkpoint**, while execution-strategy settings stay in runner configs and CLI flags, and evolutionary runs persist provenance-pinned **Run Sessions** (`wsp-run-session/v1`).

> **Status note:** `wsp evolve` accepts both `--swarm` (`wsp-swarm/v1`) and `--ensemble` (`wsp-ensemble/v1`, wrapped internally as a 1-Ensemble Swarm). The `wsp swarm {validate,run}` subcommands still wrap 1:1 Legion `spec.yaml`, while `wsp swarm recommend` generates either Legion `spec.yaml` or OpenEvolve `config.yaml` (`--kind evolve`), as runner adapters converge behind `SwarmSpec` (see [ADR-0006](adr/0006-swarm-top-level-spec-and-execution-front-door.md)).

## Core Concepts

| Term | Schema / Artifact | What it owns |
| --- | --- | --- |
| **Base Checkpoint** | `base_model` (`BaseModelSpec`) | The single pinned foundation model (`model_id`, optional `revision`, `arch`/`arch_family`/`model_type`, `num_layers`) shared in VRAM. |
| **Cartridge** | `adapter_id` (`uri`, `path`, or `recipe`) | Compact, hot-swappable low-rank weight adapter provisioned by the **Cartridge Proxy** for one **Role**. |
| **Role** | `roles.<name>` (`EnsembleRoleSpec`) | Behavioral contract (`summary`, `use_for`, `avoid_for`), `delegates_to` / `fallback_to` graph, `budget_share`, optional `guardrails`, and `frozen`/`mutable` adaptation policy. |
| **Ensemble** | `wsp-ensemble/v1` (`EnsembleSpec`) | A squad of complementary **Roles** sharing one frozen **Base Checkpoint**. `budget_share` values must sum to `1.0 ± 0.02`. |
| **Swarm** | `wsp-swarm/v1` (`SwarmSpec`) | Top-level portable spec owning `1..M` **Ensembles** (`ensembles: [...]`). Every `--ensemble` run is wrapped internally into a 1-Ensemble Swarm (`SwarmSpec.from_ensemble`). |
| **Run Session** | `wsp-run-session/v1` (`session.json`) | Durable, single-writer ledger tracking provenance hashes, committed checkpoint pointers, isolated per-segment traces, and cumulative token/budget accounting across restarts. |

See [`GLOSSARY.md`](../GLOSSARY.md) for canonical definitions and avoided synonyms.

## Composition & Route Compilation

```mermaid
flowchart LR
    EnsFlag["--ensemble squad.yaml\n(wsp-ensemble/v1)"] -->|"SwarmSpec.from_ensemble()"| Swarm["SwarmSpec\n(wsp-swarm/v1, 1..M Ensembles)"]
    SwarmFlag["--swarm swarm.yaml\n(wsp-swarm/v1)"] --> Swarm
    Swarm -->|"M == 1: role/<name>\nM > 1: ensemble/<ens>/role/<name>"| Routes["ProxyConfig\n(enforce_declared_routes=True)"]
    Swarm -->|"resolve_role_roster()\n(no implicit cycling)"| Roster["ResolvedRoleRoster\n(prompts + agent counts)"]
    Routes --> Proxy["Cartridge Proxy\n(wsp serve proxy)"]
    Roster --> Runner["Execution Strategy\n(e.g., OpenEvolve + --synthesizer-role)"]
```

### Single-Ensemble Swarm (`M == 1`)

When a Swarm contains exactly one Ensemble, `SwarmSpec` preserves backward-compatible `role/<name>` proxy routes and byte-for-byte identical prompts from `EnsembleSpec.compile_role_prompts()`:

- **Role key:** `<role_name>` (e.g., `coding`)
- **Proxy route:** `role/<role_name>` (e.g., `role/coding`)

```yaml
schema_version: wsp-swarm/v1
name: single-squad-swarm
description: One-Ensemble Swarm preserving role/<name> proxy routes.
ensembles:
  - schema_version: wsp-ensemble/v1
    name: coding-squad
    description: Complementary planner, coder, and reviewer on one frozen Base Checkpoint.
    base_model:
      model_id: Qwen/Qwen3-8B
      revision: main
      arch: qwen3
      num_layers: 36
    roles:
      planner:
        adapter_id: qwen3-8b/nemotron-orch-r16
        adapter_kind: recipe
        summary: Plan solution structure and delegate focused subtasks.
        use_for:
          - problem decomposition
          - delegation and review coordination
        avoid_for:
          - low-level numerical micro-optimization
        delegates_to:
          - solver
          - verifier
        budget_share: 0.2
      solver:
        adapter_id: hf://example-org/qwen3-8b-solver-r16
        adapter_kind: uri
        summary: Implement clean, high-scoring candidate solutions.
        use_for:
          - code generation
          - algorithmic refinement
        avoid_for:
          - skipping constraint checks
        fallback_to: planner
        budget_share: 0.6
        adaptation:
          mode: mutable
          level_a:
            enabled: true
            weight_min: 0.1
            weight_max: 1.8
            max_weight_step: 0.2
          canary:
            suite_ref: canaries/solver.jsonl
            max_truncations: 0
            min_pass_rate: 0.75
      verifier:
        adapter_id: ./cartridges/verifier-r16
        adapter_kind: path
        summary: Audit constraints, edge cases, and failure modes.
        use_for:
          - static review
          - edge-case critique
        avoid_for:
          - rewriting working algorithms unprompted
        fallback_to: planner
        budget_share: 0.2
```

> **Note:** Setting `adaptation.mode: mutable` declares policy bounds and requires an explicit `canary` block (validated by Pydantic), but does **not** automatically start online adaptation during `wsp evolve`. Callers must still wire `LiveRecipeSteward` and `TelemetryWatcher` explicitly — see [`docs/evolution-and-adaptation.md`](evolution-and-adaptation.md).

### Multi-Ensemble Swarm (`M > 1`)

When a Swarm owns multiple Ensembles, two invariants enforce safe single-proxy serving:

1. **Collision-free namespaced routes:** Every role is keyed as `<ens_name>/<role_name>` and compiled to `ensemble/<ens_name>/role/<role_name>`. Role names like `solver` or `critic` can appear in multiple Ensembles without colliding. Compiled prompts are prefixed with `[Ensemble: <ens_name>] `.
2. **Single frozen Base Checkpoint & revision consistency:** `SwarmSpec.resolve_single_base_model_id()` fails closed if Ensembles declare differing `base_model.model_id` values **or** incompatible `base_model.revision` pins (including pinned vs. unpinned mismatches, where omitted `revision` displays as `<unpinned>`).

Ensemble ordering in YAML does not affect `SwarmSpec.canonical_sha256()`, `role_route_map()`, or `compile_role_prompts()`, because Ensembles and roles are sorted canonically.

```yaml
schema_version: wsp-swarm/v1
name: dual-squad-swarm
description: Multi-Ensemble Swarm with collision-free ensemble/<ens>/role/<name> routes.
ensembles:
  - schema_version: wsp-ensemble/v1
    name: explore-squad
    base_model:
      model_id: Qwen/Qwen3-8B
      revision: abc123def456
      arch: qwen3
      num_layers: 36
    roles:
      solver:
        adapter_id: hf://example-org/qwen3-8b-explore-r16
        summary: Propose structurally distinct algorithmic approaches.
        use_for:
          - global search
          - new representations
        avoid_for:
          - micro-tuning known local optima
        delegates_to:
          - critic
        budget_share: 0.7
      critic:
        adapter_id: hf://example-org/qwen3-8b-critic-r16
        summary: Identify flaws and infeasible constructions early.
        use_for:
          - constraint checks
          - failure analysis
        avoid_for:
          - full rewrites
        fallback_to: solver
        budget_share: 0.3
  - schema_version: wsp-ensemble/v1
    name: refine-squad
    base_model:
      model_id: Qwen/Qwen3-8B
      revision: abc123def456
      arch: qwen3
      num_layers: 36
    roles:
      solver:
        adapter_id: hf://example-org/qwen3-8b-refine-r16
        summary: Tighten parameters and polish promising candidates.
        use_for:
          - local optimization
          - clean bug fixes
        avoid_for:
          - discarding verified gains
        delegates_to:
          - critic
        budget_share: 0.7
      critic:
        adapter_id: hf://example-org/qwen3-8b-critic-r16
        summary: Guard against regressions and boundary violations.
        use_for:
          - numerical sanity checks
          - regression review
        avoid_for:
          - speculative refactors
        fallback_to: solver
        budget_share: 0.3
```

Compiled proxy routes for `dual-squad-swarm`:

- `ensemble/explore-squad/role/critic` (role key: `explore-squad/critic`)
- `ensemble/explore-squad/role/solver` (role key: `explore-squad/solver`)
- `ensemble/refine-squad/role/critic` (role key: `refine-squad/critic`)
- `ensemble/refine-squad/role/solver` (role key: `refine-squad/solver`)

### Schema Validation Details

- **No extra runner fields:** Both `SwarmSpec` and `EnsembleSpec` set `model_config = {"extra": "forbid"}`. Passing execution-strategy fields such as `synthesizer`, `synthesizer_role`, or `until` inside a Swarm or Ensemble manifest fails validation.
- **Role names & graph integrity:** Role names match `^[a-z][a-z0-9_-]*$`. Self-delegation, self-fallback, and references to undeclared roles are rejected.
- **`adapter_id` whitespace hygiene:** Empty, whitespace-only, or NUL-containing `adapter_id` values are rejected. For `hf://` / `huggingface://` URIs (case-insensitive), leading, trailing, or embedded whitespace and control characters are rejected at schema validation time — matching `normalize_route_uri` / `parse_hf_passthrough_repo_id` in `src/wsp_workbench/serving/routes.py`. Valid `hf://owner/repo@revision` URIs remain accepted for local download mode, while `remote_hf_passthrough` backends require bare `hf://owner/repo`.
- **Single-variable `Ensemble` vs. `Swarm` loading:** `load_swarm_input()` rejects passing `--swarm` and `--ensemble` simultaneously.

## Role Roster & CLI Usage

Run a Swarm through `wsp evolve` with a managed separate `wsp serve proxy` subprocess (per [ADR-0002](adr/0002-separate-proxy-trust-boundaries.md) and [ADR-0005](adr/0005-ensemble-manifest-and-managed-proxy-lifecycle.md)):

```bash
wsp evolve ./my-task/initial_program.py ./my-task/evaluator.py \
  -c ./my-task/config.yaml \
  --mode swarm \
  --swarm ./dual-squad-swarm.yaml \
  --manage-proxy \
  --proxy-remote-hf-passthrough \
  --synthesizer-role refine-squad/solver \
  --role-count explore-squad/solver=1 \
  --role-count explore-squad/critic=1 \
  --role-count refine-squad/solver=1 \
  --role-count refine-squad/critic=1 \
  --swarm-agents 4 \
  --base-url http://localhost:8000/v1 \
  --sandbox docker \
  --max-token-budget 200000 \
  --out-dir ./runs/dual-squad-01
```

Key roster invariants enforced by `resolve_role_roster()` (`src/wsp_workbench/serving/swarm.py`):

- **No implicit role cycling:** If `--swarm-agents` does not match the number of declared roles and explicit `--role-count` overrides are omitted, startup fails with a `ValueError` instead of silently cycling roles.
- **Exact `--role-count` totals:** When both `--role-count` and `--swarm-agents` are given, `sum(role_counts)` must equal `--swarm-agents`.
- **No unknown keys:** Unknown keys in `--role-model`, `--role-count`, or `--synthesizer-role` fail immediately against the resolved role keys (`<role>` when `M == 1`, `<ens>/<role>` when `M > 1`).
- **Runner-side synthesis:** `--synthesizer-role` requires `--swarm`, `--ensemble`, or explicit roles for validation, and stays outside `SwarmSpec` / `EnsembleSpec`.

## Run Sessions & Fail-Closed Checkpoint Resume

Evolutionary runs executed through `wsp evolve` persist a durable **Run Session** ledger (`src/wsp_workbench/evolution/session.py`, schema `wsp-run-session/v1`) in the output directory (`--out-dir` / `--resume`):

```text
runs/dual-squad-01/
├── .session.lock                          # non-blocking fcntl.flock single-writer lock
├── session.json                           # atomic ledger (schema: wsp-run-session/v1)
└── segments/
    ├── seg-0000-<run_id>/
    │   ├── events.jsonl                   # isolated per-segment telemetry trace
    │   └── checkpoints/
    │       └── checkpoint_10/             # fsync'd before session.json points to it
    └── seg-0001-<resumed_run_id>/
        ├── events.jsonl
        └── checkpoints/
            └── checkpoint_20/
```

Resume an interrupted session:

```bash
# Default resume: enforces config_sha256 drift check + checkpoint/path validation.
# Repeat the exact --role-count / --swarm-agents flags from launch because
# config_sha256 hashes the explicit role_counts mapping (vs. None when omitted).
wsp evolve ./my-task/initial_program.py ./my-task/evaluator.py \
  -c ./my-task/config.yaml \
  --mode swarm \
  --swarm ./dual-squad-swarm.yaml \
  --manage-proxy \
  --proxy-remote-hf-passthrough \
  --synthesizer-role refine-squad/solver \
  --role-count explore-squad/solver=1 \
  --role-count explore-squad/critic=1 \
  --role-count refine-squad/solver=1 \
  --role-count refine-squad/critic=1 \
  --swarm-agents 4 \
  --base-url http://localhost:8000/v1 \
  --sandbox docker \
  --max-token-budget 200000 \
  --resume ./runs/dual-squad-01

# Strict resume: additionally requires clean, matching git_sha across session,
# current checkout, and every committed segment
wsp evolve ... --resume ./runs/dual-squad-01 --strict-resume
```

When `--out-dir` is also supplied alongside `--resume`, it must resolve to the same directory. `--strict-resume` requires `--resume`.

### Durability & Recovery Guarantees

- **Per-segment commit boundary (not live mid-run publishing):** `wsp evolve` currently calls `commit_segment()` only after execution finishes (or records a preserved zero-candidate outcome) and `service_stack.close()` exits. If a segment crashes or is hard-killed mid-run, checkpoints written during that segment remain on disk but are **not** referenced by `session.json`, and any tokens spent during the uncommitted segment escape cumulative `session.budget_spent_tokens`. In particular, a crashed first segment leaves `checkpoint_path: null`, so `--resume` refuses with `SessionCheckpointError`.
- **Single-writer lock:** `SessionLock` acquires a non-blocking exclusive `fcntl.flock` (`LOCK_EX | LOCK_NB`, mode `0o600`, `O_CLOEXEC`) on `<session-dir>/.session.lock` for the full run — including post-shutdown trace summarization and `commit_segment`. Concurrent writers fail immediately with `SessionLockError`.
- **Bottom-up checkpoint `fsync` before publish:** Before `session.json` advances `checkpoint_path`, `fsync_checkpoint_dir()` validates completeness (`metadata.json` with non-negative `int` `last_iteration`, `programs/` containing at least one parseable `*.json` object, and optional parseable `best_program_info.json`), rejects any escaping symlink inside the checkpoint tree, and calls `os.fsync` bottom-up on all regular files, subdirectories, the parent `checkpoints/` directory, and (for segment-scoped checkpoints) the enclosing segment directory.
- **Atomic ledger replacement:** `write_ledger_atomic()` writes `session.json` via a same-directory temp file (`.session.json.<rand>.tmp`), flushes, calls `os.fsync` on the file descriptor, atomically swaps via `os.replace`, and calls `os.fsync` on `<session-dir>`. Temp files are unlinked if an error occurs before replace.
- **Recoverable progress only:** `iterations_completed` only advances to the committed checkpoint's `last_iteration` (never beyond what can actually be restored) and rejects regressions below the prior committed count.
- **Per-segment isolated traces & checkpoints:** `allocate_segment_trace()` creates a fresh `segments/seg-XXXX-<run_id>/` directory with `exist_ok=False` and refuses to reuse or truncate an existing `events.jsonl`. On commit, `find_latest_checkpoint_rel(..., within_rel=seg_trace.trace_dir_rel)` restricts checkpoint discovery strictly to the current segment so orphaned or sibling checkpoints from failed retries cannot be promoted.
- **Relative path containment:** `validate_relative_session_path()` rejects empty paths, NUL bytes, backslashes, Windows drive prefixes, absolute paths (even if lexically inside `<session-dir>`), `..` traversal, root-equivalent paths, and symlinks resolving outside `<session-dir>`.
- **Non-double-counted usage & conservative budget debit:**
  - Segments record `token_source` as `"proxy"` (when `HostLLMProxy` reported complete, non-estimated usage with no separate evaluator models) or `"openevolve_log_or_checkpoint"` (fallback).
  - Proxy segments start from zero on a fresh `HostLLMProxy`, so reported totals are already deltas. Fallback segments subtract `baseline_checkpoint_totals` captured before resume and reject negative (non-monotonic) diffs.
  - Cumulative `usage_totals` sums committed per-segment `usage_delta` entries rather than re-adding restored checkpoint totals.
  - Per-segment `budget_spent_tokens` debits conservatively as `max(proxy_total_with_estimates, oe_delta_total, usage_delta["total_tokens"])`, setting `budget_estimated: true` when estimated proxy usage drives the debit. On `--resume` with `--max-token-budget`, remaining budget is `max_token_budget - session.budget_spent_tokens`; if `<= 0`, resume is refused with `SessionError`.
- **Fail-closed drift & strict provenance checks:**
  - `config_sha256` hashes canonical JSON over resolved, credential-free run inputs: `initial_program` (`filename` + `sha256`), `evaluator` (`filename` + `sha256`), `config_yaml_sha256`, `swarm_name`, `swarm_sha256`, `swarm_ensemble_count`, `ensemble_sha256` (when `M == 1`), `iterations`, `parallel_evaluations`, `seed`, `preserve_zero_candidate_outcome`, `sandbox` settings, and `generator` settings (excluding API keys). Any mismatch fails closed with `SessionDriftError`.
  - `--strict-resume` requires verifiable non-null `git_sha` and `dirty == False` on the session ledger, the current working tree, **and** every committed segment, with exact `git_sha` equality across all of them (`SessionProvenanceError`).

### Shutdown Ordering & Fail-Closed Proxy Drain

`wsp evolve` runs managed services (`ManagedCartridgeProxy`, `HostLLMProxy`, message board, sandboxes) inside an inner `contextlib.ExitStack` inside the outer `SessionLock` context so proxies stop and flush telemetry to `events.jsonl` **before** summarizing trace JSONL and calling `commit_segment()`. `board_stats = endpoint.stats()` is snapshotted while `EvoSwarmBoard`'s HTTP server is still running (it queries the board over HTTP), whereas `proxy_stats = proxy_obj.stats()` is snapshotted strictly **after** `service_stack.close()` seals admission and drains accepted in-flight `HostLLMProxy` handlers so late-finishing requests are included in `proxy_stats` and conservative `budget_spent_tokens` accounting (and in `total_tokens` and `usage_delta` when `proxy_complete` is true; estimated proxy usage or separate evaluator models still fall back to OpenEvolve counters for `total_tokens` and `usage_delta`), while a drain `TimeoutError` skips snapshotting and segment commit.

During shutdown, `HostLLMProxy.__exit__()` seals request admission, closes its listening socket, joins its in-process server thread (timeout `5s`), and waits up to `drain_timeout_s` (default `10.0s`) for accepted request handlers to finish. If handlers remain active when the deadline expires, it raises `TimeoutError` rather than silently abandoning in-flight requests.

## Explicit Boundaries & Current Limitations

- **No execution-strategy fields in Swarm/Ensemble specs:** Fields like `synthesizer`, `synthesizer_role`, iteration limits, or Legion `until` conditions are rejected by `SwarmSpec` and `EnsembleSpec`.
- **No implicit role cycling:** Roster sizing requires an exact match between declared roles and `--swarm-agents` unless explicit `--role-count` values are provided.
- **No mid-turn or uncommitted-segment recovery:** Resume restores through the last committed `checkpoints/checkpoint_*` pointer in `session.json`. Because `wsp evolve` commits segments after execution returns and shutdown exits, an abrupt crash or kill leaves uncommitted checkpoints unlinked (on a crashed first segment, `checkpoint_path` stays `null` and `--resume` fails with `SessionCheckpointError`) and uncommitted token spend outside `session.budget_spent_tokens`. Uncheckpointed in-flight generations and ephemeral Sandbox actors are discarded; managed `Cartridge Proxy` subprocesses and `HostLLMProxy` server threads start fresh on each segment.
- **Estimated token budgets are conservative, not exact:** Because `HostLLMProxy` admission control estimates prompt tokens (`~3 chars/token`) prior to completion, `budget_spent_tokens` debits estimated usage conservatively across restarts rather than guaranteeing an exact mathematical token ceiling (see [`docs/security-and-isolation.md`](security-and-isolation.md)).
- **Controlled benchmarks use separate manifests:** Developer A/B benchmarks in `experiments/run_ensemble_eval.py` enforce stricter `CampaignSession` / `experiments/manifest.py` provenance (`model_revision`, `image_digest`, `seed`, dirty-tree refusal) per [ADR-0003](adr/0003-experiments-provenance-and-dogfooding.md) and currently invoke `run_evolve()` without `session_dir` (so Run Sessions are not enabled there).
- **Legion CLI convergence pending:** `wsp swarm {validate,run}` still consumes 1:1 Legion `spec.yaml` directly (and `wsp swarm recommend` generates either Legion `spec.yaml` or OpenEvolve `config.yaml` via `--kind evolve`) while runner adapters converge behind `SwarmSpec`.

## Related Documents

- [`CHARTER.md`](../CHARTER.md) — `FR-02`, `FR-03`, `FR-04`, and `NFR-01` / `NFR-03`.
- [`GLOSSARY.md`](../GLOSSARY.md) — canonical definitions of **Swarm**, **Ensemble**, **Role**, **Cartridge**, **Base Checkpoint**, and **Run Session**.
- [ADR-0002](adr/0002-separate-proxy-trust-boundaries.md) — separate proxy trust boundaries.
- [ADR-0005](adr/0005-ensemble-manifest-and-managed-proxy-lifecycle.md) — `wsp-ensemble/v1` manifests and managed proxy subprocess lifecycle.
- [ADR-0006](adr/0006-swarm-top-level-spec-and-execution-front-door.md) — `wsp-swarm/v1` top-level spec and execution front door.
- [ADR-0007](adr/0007-run-session-ledger-and-checkpoint-resume.md) — durable Run Session ledger and fail-closed checkpoint resume.
- [`docs/security-and-isolation.md`](security-and-isolation.md) — proxy separation, Sandbox backends, and evaluator isolation.
- [`docs/evolution-and-adaptation.md`](evolution-and-adaptation.md) — evolutionary search and caller-wired `LiveRecipeSteward` adaptation.
