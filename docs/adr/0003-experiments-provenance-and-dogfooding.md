# Require Fail-Closed Campaign Manifests for Active Experiments

New **Campaign** harnesses must record and verify provenance through the fail-closed `experiments/manifest.py` contract (`write_or_verify_manifest`), refusing dirty trees by default and aborting resume if `schema`, `git_sha`, `dirty`, `config_sha256`, `model_revision`, `image_digest`, or `seed` disagrees. This trades resume convenience during rapid iteration for tamper-evident reproducibility and clear separation between exploratory smoke checks and confirmatory runs.

Legacy harnesses imported during repository consolidation remain grandfathered as-is for historical fidelity—for example, `experiments/m3_harness.py` still writes its own `wsp-m3-pilot/v1` manifest directly. Active campaign runners (`run_campaign.py`, `run_placebo_replication.py`, and `run_m42b_ext.py`) enter through `experiments/campaign_core.py`'s `CampaignSession.open(...)` fail-closed gate before executing any block, with experimental treatments configured declaratively through `CampaignSpec` / `PromptTreatment` in `experiments/py_campaign_runner.py`. Directory layout and graduation conventions live in `experiments/README.md`.

## Consequences

- Resuming an active campaign fails closed on any provenance mismatch rather than silently continuing with drifted code, configs, or runtime images.
- Code graduates from `experiments/` into `src/wsp_workbench/` only when empirical evidence earns the abstraction.
