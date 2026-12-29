# Consolidate into a `uv` Workspace with Independent Wheel Builds

We consolidated `Mad-Deecent/wsp-evolve` and `Mad-Deecent/evoswarm` into a single `uv` workspace repository (`wsp-workbench`) via full non-squashed `git subtree add`, keeping both packages as independently installable wheels rather than merging them into one Python package. Merging into one package would have dragged PyTorch and CUDA/SVD dependencies into sandboxed `evoswarm` installs, while keeping two separate repositories obscured cross-package wire contracts and scattered experiment harnesses and field notes.

## Considered Options

- **Keep two repositories with git submodules**: rejected because cross-repo refactors, shared `experiments/`, and contract tests remained fragmented across two CI pipelines and PR queues.
- **Collapse into a single `wsp_workbench` Python package**: rejected because `evoswarm` must stay lightweight and PyTorch-free for sandboxed agent hosts and CI runners.

## Consequences

- CI enforces three separate gates: standalone `wsp-evolve` wheel (Python 3.11 & 3.12 with explicit CPU PyTorch), standalone `evoswarm` wheel (Python 3.12 with an assertion that `torch` cannot be imported), and a combined cross-package integration + `experiments/` test suite.
- Both legacy repositories remain tagged `wave1-frozen` for immutable provenance until GHCR continuity and redirect banners are verified.
