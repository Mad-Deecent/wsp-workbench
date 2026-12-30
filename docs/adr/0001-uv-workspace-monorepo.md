> **Status:** Superseded by [ADR-0004](0004-unified-single-package-optional-extras.md)

# Consolidate into a `uv` Workspace with Independent Wheel Builds

We consolidated `Mad-Deecent/wsp-evolve` and `Mad-Deecent/evoswarm` into a single `uv` workspace repository (`wsp-workbench`) via full non-squashed `git subtree add`, keeping both packages as independently installable wheels rather than merging them into one Python package. Merging into one package would have dragged PyTorch and CUDA/SVD dependencies into sandboxed `evoswarm` installs, while keeping two separate repositories obscured cross-package wire contracts and scattered experiment harnesses and field notes.

## Considered Options

- **Keep two repositories with git submodules**: rejected because cross-repo refactors, shared `experiments/`, and contract tests remained fragmented across two CI pipelines and PR queues.
- **Collapse into a single `wsp_workbench` Python package**: rejected at the time because `evoswarm` had to stay lightweight and PyTorch-free for sandboxed agent hosts and CI runners (later solved cleanly via enforced optional extras in [ADR-0004](0004-unified-single-package-optional-extras.md)).

## Consequences

- Historical consolidation provenance: `wsp-evolve @ bbbc01fdbb87` and `evoswarm @ 7d1e8908b10c` were imported via non-squashed `git subtree add` before unifying into `src/wsp_workbench/` under ADR-0004.
- CI enforced separate wheel gates for PyTorch-free and CPU-PyTorch environments, preserved and expanded in ADR-0004.
