# Require Fail-Closed Campaign Manifests for Wave 2+ Experiments

Starting with Wave 2, new **Campaign** harnesses must record and verify provenance through the fail-closed `experiments/manifest.py` contract (`write_or_verify_manifest`), refusing dirty trees by default and aborting resume if `schema`, `git_sha`, `dirty`, `config_sha256`, `model_revision`, `image_digest`, or `seed` disagrees. This trades resume convenience during rapid iteration for tamper-evident reproducibility and clear separation between exploratory smoke checks and confirmatory runs.

Legacy Wave 1 harnesses imported during consolidation remain grandfathered as-is for historical fidelity—for example, `experiments/m3_harness.py` still writes its own `wsp-m3-pilot/v1` manifest directly (`:708–722`) and retains an optional `EVOSWARM_SRC` import path shim (`:945–946`). Active Wave 2+ campaign runners (`run_campaign.py`, `run_placebo_replication.py`, and `run_m42b_ext.py`) enter through `experiments/campaign_core.py`'s `CampaignSession.open(...)` fail-closed gate before executing any block, with experimental treatments configured declaratively through `CampaignSpec` / `PromptTreatment` in `experiments/py_campaign_runner.py` (retiring bespoke one-off treatment scripts such as the Wave 1 `run_caveman_ab.py`). Directory layout and graduation conventions live in `experiments/README.md`.

## Consequences

- Resuming a Wave 2+ campaign fails closed on any provenance mismatch rather than silently continuing with drifted code, configs, or runtime images.
- Code graduates from `experiments/` into `packages/wsp-evolve/` or `packages/evoswarm/` only when empirical evidence earns the abstraction.
