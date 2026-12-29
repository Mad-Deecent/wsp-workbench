# Version Experiment Drivers in Root `experiments/` with Fail-Closed Manifests

All experimental harnesses and benchmark drivers live under root `experiments/` tracked in git history, never as untracked scripts in temporary scratch directories, and write a fail-closed **Campaign Manifest** (`experiments/manifest.py`) before executing. During Wave 1, ad-hoc scripts risked obscuring exact prompts, seeds, and code revisions and made separating core library behavior from experimental glue confusing for readers. Keeping `experiments/` separate from `packages/` preserves clean library boundaries while ensuring every positive, negative, and null finding stays reproducible and auditable.

## Consequences

- Experiment scripts must import installed workspace packages rather than mutating `sys.path` to point at parent `src/` directories.
- Resuming a campaign fails closed if `schema`, `git_sha`, `dirty`, `config_sha256`, `model_revision`, `image_digest`, or `seed` disagrees with the stored manifest.
- Code graduates from `experiments/` into `packages/wsp-evolve/` or `packages/evoswarm/` only when empirical evidence earns the abstraction.
