# Wave 1 → `wsp-workbench` Migration Provenance

This repository consolidates the two Wave 1 repositories into a single `uv` workspace via `git subtree add` (full commit history and authorship preserved — no `--squash`):

| Package Path | Source Repo | Frozen Wave 1 `main` SHA | `uv.lock` SHA-256 | Notes |
| --- | --- | --- | --- | --- |
| `packages/wsp-evolve/` | `Mad-Deecent/wsp-evolve` | `bbbc01fdbb8716d4786a63b03fc954859274ff8b` | `unavailable (not committed in frozen tree)`* | Approved PRs `#20` (`4c6909d7082e78a7e91cd3e7d7cc5e4ec8e51f6e`) and `#21` (`071d1b4b6a42610e67aec6226a3f3bf8687b0fba`) remain open on the legacy repo pending owner ruleset approval; their reviewed `hack/experiments/` content is imported into root `experiments/` in PR #1. *The untracked local Wave 1 `uv.lock` on the build host had SHA-256 `3f8f41f5e6585cc32d0ad68f5f3766f7bd783fdd680c126ce612f2a65b5dc368`, not committed in `bbbc01fdbb87`. |
| `packages/evoswarm/` | `Mad-Deecent/evoswarm` | `7d1e8908b10c470238272ae88103a9888c68c9de` | `2220cf71dcc652b2db5ab5a15c8df5b38675c8253972fd46f222acd78fadc9fe` | Tagged `wave1-frozen`. Includes merged PRs `#3` (`fa8c2d6`) and `#4` (`7d1e890`). |

## Cutover Gates
1. Independent wheel-install CI for `packages/wsp-evolve` (Python 3.11 & 3.12, explicit CPU PyTorch) and `packages/evoswarm` (Python 3.12, no PyTorch).
2. Cross-package integration tests (including executing `evoswarm_bridge.py`-generated scaffolds with nullable structured layer profiles).
3. Keep `ghcr.io/mad-deecent/evoswarm-sandbox` package name; verify SHA-only multi-arch publish from `wsp-workbench` after granting Actions write access before transferring `latest`.
4. Vendor MIT `mattpocock/skills` (`domain-modeling`, `codebase-design`, `improve-codebase-architecture`) pinned at commit `558baad362af1352fb24c7998d758ba15ed8d581` under `.agents/skills/` (separate from parent `MITNC-1.0`).
5. Archive legacy repositories last, after GHCR continuity and HF model-card links are verified.
