# Recipe & Scorecard Catalog Schema (`wsp-recipe/v1`, `wsp-scorecard/v1`)

Instead of hosting derived weight binaries (which inherit upstream model license restrictions), the local `recipes/` catalog stores **declarative ~2 KB YAML recipes** plus a **verified `scorecard.json`**. Any user can deterministically compile a recipe against their own local or Hugging Face checkpoints with `wsp weights build`.

## Domain Glossary (Ubiquitous Language)

| Term | Meaning |
| :--- | :--- |
| **Recipe** | Declarative `~2 KB` YAML (`wsp-recipe/v1`) specifying base model, donor checkpoints, SVD rank bands, and layer/module weighting profiles. |
| **Scorecard** | Evaluation record (`wsp-scorecard/v1`, `scorecard.json`) binding benchmark metrics, guardrails, and paired stats to a recipe's canonical SHA-256. |
| **Catalog** | A pluggable collection of recipes (`bundled` default under `recipes/`, local directory/`catalog.json`, `github:owner/repo[@ref][:subdir]`, or static `http(s)://` URL). No central backend required. |
| **Scorecard Gates** | The automated pass/fail checklist verified by `wsp weights validate-recipe --require-scorecard-gates` (zero errors, `p<0.05` vs base & random control, `guardrails_passed == true`, matching recipe SHA). |
| **Cartridge** | A compiled, hot-swappable adapter binary (`PEFT` LoRA, `GGUF` v3 LoRA, or merged checkpoint) produced by `wsp weights build` from a Recipe. |

## Pluggable Catalog Sources (`--catalog` / `WSP_CATALOG`)

`wsp weights list-recipes`, `wsp weights validate-recipe`, `wsp weights build`, and `wsp scaffold --recipe` all accept `--catalog` (or env var `WSP_CATALOG`):

| Source | Example | Behavior |
| :--- | :--- | :--- |
| Default (bundled) | *(omitted)* | Reads `recipes/` bundled with `wsp-workbench` (100% offline). |
| Local directory / index | `--catalog ./my_recipes` or `--catalog ./catalog.json` | Scans `**/recipe.yaml` or loads a `wsp-catalog/v1` index. |
| GitHub repository | `--catalog github:owner/repo[@ref][:subdir]` | Fetches `catalog.json` (or `<slug>/recipe.yaml` directly) via `raw.githubusercontent.com`. Default `ref=main`, `subdir=recipes`. |
| Static HTTPS URL | `--catalog https://example.org/catalog.json` | Fetches JSON index or single `recipe.yaml` + optional sibling `scorecard.json`. |

### Catalog Index Format (`catalog.json`, `wsp-catalog/v1`)

```json
{
  "schema_version": "wsp-catalog/v1",
  "name": "my-wsp-catalog",
  "recipes": [
    {
      "slug": "qwen2.5-1.5b/simplerl-band0-4",
      "recipe": "qwen2.5-1.5b/simplerl-band0-4/recipe.yaml",
      "scorecard": "qwen2.5-1.5b/simplerl-band0-4/scorecard.json"
    }
  ]
}
```

## Submitting a Recipe to the Local Catalog (PR Checklist)

1. Place your files under `recipes/<base-family>/<slug>/`:
   - `recipe.yaml` (`schema_version: wsp-recipe/v1`)
   - `scorecard.json` (`schema_version: wsp-scorecard/v1`)
2. Include exact `base_model.model_id` and `donors[].model_id` (pin `revision` SHAs when possible).
3. Ensure `band_weights` slices are strictly disjoint (`lo:hi` with `0 <= lo < hi <= 64`).
4. Verify your scorecard passes all catalog scorecard gates:
   ```bash
   wsp weights validate-recipe recipes/<base-family>/<slug> --require-scorecard-gates
   ```
   Required gates:
   - `n_errors == 0`
   - `vs_base`: `delta > 0` and paired problem-cluster permutation `perm_p < 0.05`
   - `vs_spectrum_matched_randctrl`: `delta > 0` and `perm_p < 0.05` (generate control with `wsp weights build ... --randctrl-seed 3407`)
   - `guardrails_passed == true`
   - `recipe_sha256` matches `recipe.canonical_sha256()`

> **Scorecard gates vs. research acceptance criteria:** Passing the catalog scorecard gates above certifies reproducibility, safety guardrails, and statistically significant lift over both the unpatched base model and a spectrum-matched random control. Note that `verify_scorecard_gates()` validates the submitted scorecard schema/values and trusts the submitted `guardrails_passed` boolean rather than independently re-evaluating raw benchmark outputs. It is intentionally distinct from stricter project-specific research acceptance criteria (for example, `wsp-quantum` Phase 9 evaluated whether a `35 MB` `r=16` candidate beat an earlier `8.85 MB` `r=4` seed on headline single-turn STEM — where `oe-tapered-safe-r16` tied on STEM accuracy while passing all `6/6` guardrails and rescuing `JSON-ToolCall` from `56.25%` to `75.00%`).

Community voting and discussion can live directly on GitHub Pull Requests and Discussions without needing any custom backend database.
