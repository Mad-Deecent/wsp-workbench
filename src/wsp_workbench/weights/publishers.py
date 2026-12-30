"""Pluggable cartridge publishers (Seam 3): Hugging Face, GitHub Releases, and S3."""
from __future__ import annotations

import json
import mimetypes
import os
import re
import shutil
import tempfile
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import yaml

from wsp_workbench.weights.exporters import read_gguf_metadata
from wsp_workbench.weights.schema import RecipeSpec, ScorecardSpec

_SUPPORTED_PROVIDERS: frozenset[str] = frozenset({"hf", "github", "s3"})
_SCHEME_MAP: dict[str, str] = {
    "hf": "hf",
    "huggingface": "hf",
    "github": "github",
    "gh": "github",
    "s3": "s3",
}
_RECOGNIZED_ARTIFACTS: frozenset[str] = frozenset(
    {"adapter_model.safetensors", "adapter_config.json", "model.safetensors"}
)
_GH_API_BASE = "https://api.github.com"


@dataclass(frozen=True)
class PublishResult:
    """Outcome of publishing (or dry-running) a compiled WSP cartridge."""

    provider: str
    destination: str
    url: str
    files: tuple[str, ...]
    dry_run: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "provider": self.provider,
            "destination": self.destination,
            "url": self.url,
            "files": list(self.files),
            "dry_run": self.dry_run,
            "metadata": dict(self.metadata),
        }


class CartridgePublisher(Protocol):
    """Uniform interface implemented by each cartridge distribution backend."""

    provider_name: str

    def publish(self, cartridge_path: Path | str, destination: str, **kwargs: Any) -> PublishResult:
        ...


def parse_publish_target(target: str, explicit_provider: str = "") -> tuple[str, str]:
    """Parse a target URI (`hf://`, `github://`, `gh://`, `s3://`) or bare destination + `--to`."""
    raw = target.strip()
    if not raw:
        raise ValueError("Publish target must be non-empty.")

    provider = ""
    dest = raw
    if "://" in raw:
        scheme, rest = raw.split("://", 1)
        provider = _SCHEME_MAP.get(scheme.lower(), "")
        if not provider:
            raise ValueError(
                f"Unsupported target scheme {scheme!r} in {target!r}; "
                "use hf://, github://, gh://, or s3://."
            )
        dest = rest.strip("/")
    elif explicit_provider.strip():
        norm = explicit_provider.strip().lower()
        provider = _SCHEME_MAP.get(norm, norm)
        if provider not in _SUPPORTED_PROVIDERS and provider not in _PUBLISHERS:
            raise ValueError(
                f"Unsupported provider {explicit_provider!r}; expected one of "
                f"{sorted(_SUPPORTED_PROVIDERS | set(_PUBLISHERS))}."
            )
    else:
        raise ValueError(
            f"Cannot infer publisher for target {target!r}. "
            "Use a URI scheme (hf://, github://, s3://) or pass provider/--to."
        )

    if explicit_provider.strip() and "://" in raw:
        norm = _SCHEME_MAP.get(explicit_provider.strip().lower(), explicit_provider.strip().lower())
        if norm != provider:
            raise ValueError(
                f"Target scheme {provider!r} conflicts with explicit provider {explicit_provider!r}."
            )

    if not dest:
        raise ValueError(f"Empty destination in target {target!r}.")
    if provider == "hf":
        parts = [p for p in dest.split("/") if p]
        if len(parts) != 2:
            raise ValueError(f"Invalid Hugging Face repo ID {dest!r}; expected owner/repo.")
        dest = f"{parts[0]}/{parts[1]}"
    elif provider == "github":
        repo_part = dest.split("@", 1)[0]
        parts = [p for p in repo_part.split("/") if p]
        if len(parts) != 2:
            raise ValueError(
                f"Invalid GitHub target {dest!r}; expected owner/repo or owner/repo@tag."
            )
    elif provider == "s3":
        bucket = dest.split("/", 1)[0].strip()
        if not bucket:
            raise ValueError(f"Invalid S3 destination {dest!r}; expected bucket or bucket/prefix.")
    return provider, dest


def collect_cartridge_files(cartridge_path: Path | str) -> tuple[Path, list[Path]]:
    """Validate a cartridge directory or `.gguf` file and return `(root_dir, files)`."""
    p = Path(cartridge_path).resolve()
    if not p.exists():
        raise FileNotFoundError(f"Cartridge path does not exist: {p}")
    if p.is_file():
        if p.suffix.lower() != ".gguf":
            raise ValueError(
                f"Single-file cartridge must be a .gguf adapter; got {p.name!r}."
            )
        return p.parent, [p]

    files = sorted(
        f for f in p.iterdir()
        if f.is_file() and not f.name.startswith(".") and not f.name.endswith(".tmp")
    )
    names = {f.name for f in files}
    has_recognized = bool(names & _RECOGNIZED_ARTIFACTS) or any(
        f.suffix.lower() == ".gguf" for f in files
    )
    if not has_recognized:
        raise ValueError(
            f"No recognized cartridge artifacts found in {p} "
            "(expected adapter_model.safetensors, adapter_config.json, model.safetensors, or *.gguf)."
        )
    return p, files


def _read_cartridge_info(cartridge_path: Path | str) -> dict[str, Any]:
    root, files = collect_cartridge_files(cartridge_path)
    names = {f.name for f in files}
    meta: dict[str, Any] = {}
    meta_path = root / "wsp_metadata.json"
    if meta_path.exists():
        try:
            parsed = json.loads(meta_path.read_text(encoding="utf-8"))
            if isinstance(parsed, dict):
                meta.update(parsed)
        except (OSError, json.JSONDecodeError):
            pass

    if "adapter_model.safetensors" in names or "adapter_config.json" in names:
        fmt = "peft"
        cfg_path = root / "adapter_config.json"
        if cfg_path.exists():
            try:
                acfg = json.loads(cfg_path.read_text(encoding="utf-8"))
                meta.setdefault("r", acfg.get("r"))
                meta.setdefault("target_modules", acfg.get("target_modules"))
            except (OSError, json.JSONDecodeError):
                pass
    elif any(f.suffix.lower() == ".gguf" for f in files):
        fmt = "gguf"
        gguf_file = next(f for f in files if f.suffix.lower() == ".gguf")
        meta.setdefault("gguf_file", gguf_file.name)
        try:
            gmeta = read_gguf_metadata(gguf_file)
            kv = gmeta.get("kv") or {}
            meta.setdefault("name", kv.get("general.name"))
            meta.setdefault("general_architecture", kv.get("general.architecture"))
            if kv.get("adapter.lora.alpha") is not None:
                meta.setdefault("r", round(float(kv["adapter.lora.alpha"])))
            if kv.get("wsp.base_config_sha256"):
                meta.setdefault("base_config_sha256", kv["wsp.base_config_sha256"])
        except (OSError, ValueError):
            pass
    else:
        fmt = "merged"

    meta["format"] = fmt
    return meta


_HF_REPO_RE = re.compile(r"^[A-Za-z0-9._-]+/[A-Za-z0-9._-]+$")


def _md_cell(value: object) -> str:
    return re.sub(r"[\r\n]+", " ", str(value)).replace("|", r"\|")


def _hf_model_link(model_id: str) -> str:
    if model_id and _HF_REPO_RE.fullmatch(model_id) and ".." not in model_id.split("/"):
        return f"[`{_md_cell(model_id)}`](https://huggingface.co/{model_id})"
    return f"`{_md_cell(model_id)}`"


def _format_layer_profile(profile: object) -> str:
    if isinstance(profile, str):
        return _md_cell(profile)
    if isinstance(profile, dict):
        if "kind" in profile:
            from wsp_workbench.weights.schema import LayerProfileSpec

            try:
                return _format_layer_profile(LayerProfileSpec.model_validate(profile))
            except Exception:  # noqa: BLE001 - fall back to compact summary
                pass
        return f"per-layer dict (`{len(profile)}` entries)"
    kind = getattr(profile, "kind", None)
    if kind == "ramp":
        start = getattr(profile, "start", None)
        end = getattr(profile, "end", None)
        lo = getattr(profile, "lo", None)
        hi = getattr(profile, "hi", None)
        if start is not None and end is not None:
            span = ""
            if lo is not None and hi is not None:
                span = f" (layers `{lo}–{hi}`)"
            elif lo is not None:
                span = f" (layers `{lo}–end`)"
            return f"ramp `{start} → {end}`{span}"
    if kind == "three_zone":
        early = getattr(profile, "early", None)
        middle = getattr(profile, "middle", None)
        late = getattr(profile, "late", None)
        return f"three_zone (`{early}` / `{middle}` / `{late}`)"
    if kind == "explicit":
        weights = getattr(profile, "weights", None) or {}
        return f"explicit (`{len(weights)}` layers)"
    return _md_cell(kind or profile)


def render_model_card(
    cartridge_path: Path | str,
    *,
    destination: str,
    scorecard: ScorecardSpec | None = None,
    recipe: RecipeSpec | None = None,
) -> str:
    """Render a plain-English, progressive-disclosure Hugging Face `README.md` model card."""
    _root, files = collect_cartridge_files(cartridge_path)
    info = _read_cartridge_info(cartridge_path)
    fmt = str(info.get("format") or "peft")
    name = str(
        (recipe.slug if recipe is not None else "")
        or info.get("slug")
        or info.get("name")
        or Path(cartridge_path).name
    )
    title = str((recipe.title if recipe is not None else "") or name)
    base_model = str(
        (recipe.base_model.model_id if recipe is not None else "")
        or info.get("base_model")
        or ""
    )
    rank = info.get("r")
    dtype = info.get("lora_dtype") or ""
    base_sha = str(info.get("base_config_sha256") or "")
    target_mods = info.get("target_modules") or []
    gguf_file = str(info.get("gguf_file") or "adapter_model.gguf")
    primary_bytes = sum(
        f.stat().st_size
        for f in files
        if f.suffix.lower() in (".safetensors", ".gguf")
    )
    size_label = f"{primary_bytes / (1024 * 1024):.2f} MB" if primary_bytes > 0 else "compact"
    alias = re.sub(r"[^a-zA-Z0-9._-]+", "-", Path(destination).name).strip("-") or "wsp-lora"
    is_adapter = fmt in ("peft", "gguf")

    tags = ["wsp-workbench", "weight-space-programming"]
    if is_adapter:
        tags.append("lora")
    tags.append(fmt)
    if recipe is not None:
        for t in recipe.tags:
            if t not in tags:
                tags.append(t)

    fm: dict[str, Any] = {
        "license": "other",
        "license_name": "mitnc-1.0",
        "license_link": "https://github.com/Mad-Deecent/wsp-workbench/blob/main/LICENSE",
        "tags": tags,
    }
    if base_model:
        fm["base_model"] = base_model
    if fmt == "peft":
        fm["library_name"] = "peft"

    base_link = _hf_model_link(base_model) if base_model else "the matching base model"

    lines = [
        "---",
        yaml.safe_dump(fm, sort_keys=False).strip(),
        "---",
        "",
        f"# {title}",
        "",
    ]

    if is_adapter:
        lines.append(
            f"A compact **{size_label} LoRA adapter** (*not* a standalone LLM) that snaps onto "
            f"{base_link} — built with **zero fine-tuning and zero gradient descent** using "
            "[wsp-workbench](https://github.com/Mad-Deecent/wsp-workbench)."
        )
    else:
        lines.append(
            f"A merged checkpoint compiled from {base_link} with **zero fine-tuning** using "
            "[wsp-workbench](https://github.com/Mad-Deecent/wsp-workbench)."
        )

    if recipe is not None and recipe.description:
        lines.extend(["", recipe.description])

    # At a Glance highlights
    lines.extend(["", "## At a Glance", "", "| | Details |", "| --- | --- |"])
    lines.append(
        f"| **Size / Format** | `{_md_cell(size_label)}` (`{_md_cell(fmt)}`"
        + (f", rank `r={_md_cell(rank)}`" if rank is not None else "")
        + (f", `{_md_cell(dtype)}`" if dtype else "")
        + ") |"
    )
    if base_model:
        lines.append(f"| **Base model** | {base_link} |")
    if scorecard is not None:
        lines.append(
            f"| **vs. Base (`N={scorecard.dataset_n}`)** | "
            f"**{scorecard.vs_base.delta:+.4f}** (`p={scorecard.vs_base.perm_p:.4g}`) |"
        )
        lines.append(
            f"| **vs. Random Control** | "
            f"**{scorecard.vs_spectrum_matched_randctrl.delta:+.4f}** "
            f"(`p={scorecard.vs_spectrum_matched_randctrl.perm_p:.4g}`) |"
        )
        if recipe is not None:
            gate_fails = scorecard.verify_scorecard_gates(recipe)
            glance_status = "PASS" if not gate_fails else "PRESET (see scorecard)"
            lines.append(
                f"| **Catalog gate** | `{glance_status}` (`guardrails={scorecard.guardrails_passed}`, `errors={scorecard.n_errors}`) |"
            )
        else:
            lines.append(
                f"| **Guardrails** | `{'PASS' if scorecard.guardrails_passed else 'PRESET (see scorecard)'}` (`errors={scorecard.n_errors}`) |"
            )

    # Copy-paste Quick Start
    lines.extend(["", "## Quick Start", ""])
    if fmt == "peft":
        serve_base = base_model or "<base-model-id>"
        adapter_ref = (
            destination
            if _HF_REPO_RE.fullmatch(destination) and ".." not in destination.split("/")
            else "<local-path-or-hf-repo>"
        )
        lines.extend(
            [
                "### Python (`transformers` + `peft`)",
                "",
                "```python",
                "import torch",
                "from peft import PeftModel",
                "from transformers import AutoModelForCausalLM, AutoTokenizer",
                "",
                f'base_id = "{serve_base}"',
                f'adapter_id = "{adapter_ref}"',
                "",
                "tokenizer = AutoTokenizer.from_pretrained(base_id)",
                'base = AutoModelForCausalLM.from_pretrained(base_id, dtype=torch.bfloat16, device_map="auto")',
                "model = PeftModel.from_pretrained(base, adapter_id)",
                "```",
                "",
                "### vLLM (`--enable-lora`)",
                "",
                "```bash",
                f"vllm serve {serve_base} --enable-lora \\",
                f"  --lora-modules {alias}=<local-path-to-{destination.split('/')[-1]}>",
                "```",
                "",
                "### With `wsp`",
                "",
                "```bash",
                "wsp evolve initial_program.py evaluator.py \\",
                "  --mode swarm --role-model solver=" + alias,
                "```",
            ]
        )
    elif fmt == "gguf":
        lines.extend(
            [
                "### `llama.cpp`",
                "",
                "```bash",
                f"llama-server -m <base-model.gguf> --lora {gguf_file} --jinja --port 8000",
                "```",
                "",
                "### Ollama `Modelfile`",
                "",
                "```dockerfile",
                "FROM <base-model>",
                f"ADAPTER ./{gguf_file}",
                "```",
                "",
                "*Honest note on GGUF:* Binary format is spec-verified against upstream `llama.cpp` and unit-tested (`fp32`/`fp16`/`bf16`). Live quantized (`Q4_K_M`/`Q8_0`) accuracy parity checks should be verified per base model.",
            ]
        )
    else:
        lines.extend(
            [
                "```bash",
                f"vllm serve <local-path-to-{destination.split('/')[-1]}>",
                "```",
            ]
        )

    # Scorecard / Benchmarks
    if scorecard is not None:
        lines.extend(["", "## Scorecard", ""])
        if recipe is not None:
            fails = scorecard.verify_scorecard_gates(recipe)
            status = "PASS" if not fails else f"PRESET ({'; '.join(fails)})"
            lines.append(f"- Gate status: **{status}**")
        lines.append(
            f"- Dataset: `{scorecard.dataset_name}` (`N={scorecard.dataset_n}`, "
            f"`errors={scorecard.n_errors}`, `guardrails_passed={scorecard.guardrails_passed}`)"
        )
        lines.append(
            f"- vs base: `{scorecard.vs_base.delta:+.4f}` (`p={scorecard.vs_base.perm_p:.4g}`)"
        )
        lines.append(
            f"- vs spectrum-matched random control: "
            f"`{scorecard.vs_spectrum_matched_randctrl.delta:+.4f}` "
            f"(`p={scorecard.vs_spectrum_matched_randctrl.perm_p:.4g}`)"
        )
        if scorecard.metrics:
            lines.extend(["", "| Metric | Value |", "| --- | ---: |"])
            for k, v in scorecard.metrics.items():
                lines.append(f"| `{_md_cell(k)}` | `{_md_cell(v)}` |")
        if scorecard.notes:
            lines.extend(["", scorecard.notes])

    # Plain-English donor recipe breakdown
    if recipe is not None and recipe.donors:
        lines.extend(
            [
                "",
                "## How It Was Built (Donor Recipe)",
                "",
                r"For each donor sharing the same base architecture and tokenizer, `wsp-workbench` computes the weight delta $\Delta W = W_{\text{donor}} - W_{\text{base}}$, extracts its top singular directions via streaming SVD, and blends them using the recipe profile below.",
                "",
                "| Donor | Weight | Layer Profile |",
                "| --- | :---: | --- |",
            ]
        )
        for d in recipe.donors:
            dlink = _hf_model_link(d.model_id)
            prof = _format_layer_profile(d.layer_profile)
            lines.append(f"| {dlink} | `{_md_cell(d.weight)}` | {prof} |")

    # Honest expectations
    lines.extend(["", "## What This Will (and Won't) Do", ""])
    if is_adapter:
        lines.extend(
            [
                "- **Will** transfer and blend compact RL post-training behaviors directly onto the matching base checkpoint without fine-tuning.",
                "- **Will not** turn a small model into a frontier `70B+` or cloud reasoning model, or invent capabilities absent from its donor checkpoints.",
                "- **Will not** work on a different base architecture or tokenizer — pair strictly with the base model listed above.",
            ]
        )
    else:
        lines.extend(
            [
                "- **Will** run standalone with no separate base model required, carrying blended RL post-training behaviors from the recipe.",
                "- **Will not** turn a small model into a frontier `70B+` or cloud reasoning model, or invent capabilities absent from its donor checkpoints.",
            ]
        )
    lines.append(
        "- **License:** Distributed under **MITNC-1.0** (source-available license with specific exclusions — see [LICENSE](https://github.com/Mad-Deecent/wsp-workbench/blob/main/LICENSE))."
    )

    # Technical provenance at the bottom (progressive disclosure)
    lines.extend(
        [
            "",
            "## Technical Provenance",
            "",
            "| Field | Value |",
            "| --- | --- |",
            f"| Recipe slug | `{_md_cell(name)}` |",
            f"| Destination | `{_md_cell(destination)}` |",
            f"| Format | `{_md_cell(fmt)}` |",
        ]
    )
    if base_model:
        lines.append(f"| Base model | `{_md_cell(base_model)}` |")
    if rank is not None:
        lines.append(f"| Rank (`r`) | `{_md_cell(rank)}` |")
    if dtype:
        dtype_label = "LoRA dtype" if is_adapter else "Dtype"
        lines.append(f"| {dtype_label} | `{_md_cell(dtype)}` |")
    if target_mods:
        lines.append(f"| Target modules | `{_md_cell(', '.join(str(m) for m in target_mods))}` |")
    if base_sha:
        lines.append(f"| Base `config.json` SHA-256 | `{_md_cell(base_sha[:12])}` |")
    if recipe is not None:
        lines.append(f"| Recipe SHA-256 | `{recipe.canonical_sha256()[:12]}` |")
        lines.append(f"| Rebuild command | `wsp weights build {_md_cell(recipe.slug)} --bases-dir ./bases --out ./out` |")

    lines.append("")
    return "\n".join(lines)


def _stage_bundle(
    cartridge_path: Path | str,
    stage_dir: Path,
    *,
    destination: str,
    scorecard: ScorecardSpec | None = None,
    recipe: RecipeSpec | None = None,
    generate_card: bool = True,
) -> tuple[list[Path], str]:
    """Copy cartridge artifacts into `stage_dir`, optionally adding `scorecard.json` & `README.md`."""
    _root, source_files = collect_cartridge_files(cartridge_path)
    staged: list[Path] = []
    present_names: set[str] = set()
    for src in source_files:
        dst = stage_dir / src.name
        shutil.copy2(src, dst)
        staged.append(dst)
        present_names.add(src.name)

    if scorecard is not None and "scorecard.json" not in present_names:
        sc_dst = stage_dir / "scorecard.json"
        sc_dst.write_text(json.dumps(scorecard.model_dump(), indent=2) + "\n", encoding="utf-8")
        staged.append(sc_dst)
        present_names.add("scorecard.json")

    card_text = render_model_card(
        cartridge_path, destination=destination, scorecard=scorecard, recipe=recipe
    )
    if generate_card and "README.md" not in present_names:
        readme_dst = stage_dir / "README.md"
        readme_dst.write_text(card_text, encoding="utf-8")
        staged.append(readme_dst)
    elif (stage_dir / "README.md").exists():
        card_text = (stage_dir / "README.md").read_text(encoding="utf-8")

    return sorted(staged, key=lambda p: p.name), card_text


def _guess_content_type(path: Path) -> str:
    if path.suffix.lower() == ".safetensors":
        return "application/octet-stream"
    if path.suffix.lower() == ".gguf":
        return "application/octet-stream"
    if path.suffix.lower() == ".json":
        return "application/json"
    if path.suffix.lower() == ".md":
        return "text/markdown"
    guessed, _ = mimetypes.guess_type(path.name)
    return guessed or "application/octet-stream"


def _derive_release_tag(cartridge_path: Path | str, recipe: RecipeSpec | None = None) -> str:
    info = _read_cartridge_info(cartridge_path)
    raw = str(
        (recipe.slug.split("/")[-1] if recipe is not None else "")
        or info.get("name")
        or Path(cartridge_path).stem
    )
    slug = re.sub(r"[^a-zA-Z0-9._-]+", "-", raw).strip("-.") or "cartridge"
    return f"cartridge-{slug}"


class HuggingFacePublisher:
    """Publish a WSP cartridge directory to a Hugging Face model repository."""

    provider_name = "hf"

    def publish(
        self,
        cartridge_path: Path | str,
        destination: str,
        *,
        private: bool = False,
        token: str = "",
        revision: str = "",
        commit_message: str = "",
        scorecard: ScorecardSpec | None = None,
        recipe: RecipeSpec | None = None,
        generate_card: bool = True,
        dry_run: bool = False,
        api: Any = None,
        **_: Any,
    ) -> PublishResult:
        _, repo_id = parse_publish_target(destination, explicit_provider="hf")
        url = f"https://huggingface.co/{repo_id}"
        with tempfile.TemporaryDirectory(prefix="wsp-hf-stage-") as tmp:
            stage_dir = Path(tmp)
            staged, _card = _stage_bundle(
                cartridge_path,
                stage_dir,
                destination=repo_id,
                scorecard=scorecard,
                recipe=recipe,
                generate_card=generate_card,
            )
            file_names = tuple(p.name for p in staged)
            if dry_run:
                return PublishResult(
                    provider=self.provider_name,
                    destination=repo_id,
                    url=url,
                    files=file_names,
                    dry_run=True,
                    metadata={"private": private, "revision": revision or "main"},
                )

            hf_api = api
            if hf_api is None:
                try:
                    from huggingface_hub import HfApi
                except ImportError as exc:
                    raise ImportError(
                        "Install huggingface_hub (`pip install 'wsp-workbench[hub]'`) "
                        "to push to Hugging Face."
                    ) from exc
                resolved_token = token or os.environ.get("HF_TOKEN") or None
                hf_api = HfApi(token=resolved_token)

            hf_api.create_repo(
                repo_id=repo_id, repo_type="model", private=private, exist_ok=True
            )
            hf_api.upload_folder(
                folder_path=str(stage_dir),
                repo_id=repo_id,
                repo_type="model",
                revision=revision or None,
                commit_message=commit_message or f"Upload WSP cartridge {repo_id}",
            )
            return PublishResult(
                provider=self.provider_name,
                destination=repo_id,
                url=url,
                files=file_names,
                dry_run=False,
                metadata={"private": private, "revision": revision or "main"},
            )


class GitHubReleasePublisher:
    """Publish a WSP cartridge as assets on a GitHub Release (stdlib HTTP only)."""

    provider_name = "github"

    def publish(
        self,
        cartridge_path: Path | str,
        destination: str,
        *,
        tag: str = "",
        private: bool = False,
        token: str = "",
        overwrite: bool = True,
        scorecard: ScorecardSpec | None = None,
        recipe: RecipeSpec | None = None,
        generate_card: bool = True,
        dry_run: bool = False,
        opener: Any = None,
        **_: Any,
    ) -> PublishResult:
        _, raw_dest = parse_publish_target(destination, explicit_provider="github")
        if "@" in raw_dest:
            repo_part, uri_tag = raw_dest.split("@", 1)
            resolved_tag = tag.strip() or uri_tag.strip()
        else:
            repo_part = raw_dest
            resolved_tag = tag.strip() or _derive_release_tag(cartridge_path, recipe=recipe)
        owner, repo = repo_part.split("/", 1)
        rel_url = f"https://github.com/{owner}/{repo}/releases/tag/{resolved_tag}"
        norm_dest = f"{owner}/{repo}@{resolved_tag}"

        with tempfile.TemporaryDirectory(prefix="wsp-gh-stage-") as tmp:
            stage_dir = Path(tmp)
            staged, card_text = _stage_bundle(
                cartridge_path,
                stage_dir,
                destination=norm_dest,
                scorecard=scorecard,
                recipe=recipe,
                generate_card=generate_card,
            )
            file_names = tuple(p.name for p in staged)
            if dry_run:
                return PublishResult(
                    provider=self.provider_name,
                    destination=norm_dest,
                    url=rel_url,
                    files=file_names,
                    dry_run=True,
                    metadata={"tag": resolved_tag, "draft": private},
                )

            gh_token = (
                token or os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN") or ""
            ).strip()
            if not gh_token:
                raise ValueError(
                    "GitHub token required: pass --token or set GITHUB_TOKEN / GH_TOKEN."
                )
            open_fn = opener or urllib.request.urlopen
            api_headers = {
                "Authorization": f"Bearer {gh_token}",
                "Accept": "application/vnd.github+json",
                "User-Agent": "wsp-workbench/0.4.0",
            }

            def _json_req(method: str, url: str, payload: dict[str, Any] | None = None) -> Any:
                data = json.dumps(payload).encode("utf-8") if payload is not None else None
                headers = dict(api_headers)
                if data is not None:
                    headers["Content-Type"] = "application/json"
                req = urllib.request.Request(url, data=data, headers=headers, method=method)
                with open_fn(req, timeout=60) as resp:
                    raw = resp.read()
                    return json.loads(raw.decode("utf-8")) if raw else {}

            release: dict[str, Any] | None = None
            tag_url = f"{_GH_API_BASE}/repos/{owner}/{repo}/releases/tags/{urllib.parse.quote(resolved_tag)}"
            try:
                release = _json_req("GET", tag_url)
            except urllib.error.HTTPError as exc:
                if exc.code != 404:
                    raise

            if release is None:
                release = _json_req(
                    "POST",
                    f"{_GH_API_BASE}/repos/{owner}/{repo}/releases",
                    {
                        "tag_name": resolved_tag,
                        "name": resolved_tag,
                        "body": card_text,
                        "draft": bool(private),
                    },
                )

            upload_tmpl = str(release["upload_url"]).split("{", 1)[0]
            existing_assets = {
                str(a["name"]): str(a["url"]) for a in (release.get("assets") or [])
            }
            for fpath in staged:
                if fpath.name in existing_assets:
                    if not overwrite:
                        continue
                    del_req = urllib.request.Request(
                        existing_assets[fpath.name], headers=api_headers, method="DELETE"
                    )
                    with open_fn(del_req, timeout=60):
                        pass
                qname = urllib.parse.quote(fpath.name)
                up_headers = {
                    **api_headers,
                    "Content-Type": _guess_content_type(fpath),
                }
                up_req = urllib.request.Request(
                    f"{upload_tmpl}?name={qname}",
                    data=fpath.read_bytes(),
                    headers=up_headers,
                    method="POST",
                )
                with open_fn(up_req, timeout=300):
                    pass

            html_url = str(release.get("html_url") or rel_url)
            return PublishResult(
                provider=self.provider_name,
                destination=norm_dest,
                url=html_url,
                files=file_names,
                dry_run=False,
                metadata={"tag": resolved_tag, "draft": bool(release.get("draft", private))},
            )


class S3Publisher:
    """Publish a WSP cartridge bundle to S3 or any S3-compatible object store."""

    provider_name = "s3"

    def publish(
        self,
        cartridge_path: Path | str,
        destination: str,
        *,
        endpoint_url: str = "",
        region: str = "",
        scorecard: ScorecardSpec | None = None,
        recipe: RecipeSpec | None = None,
        generate_card: bool = True,
        dry_run: bool = False,
        client: Any = None,
        **_: Any,
    ) -> PublishResult:
        _, raw_dest = parse_publish_target(destination, explicit_provider="s3")
        if "/" in raw_dest:
            bucket, prefix = raw_dest.split("/", 1)
            prefix = prefix.strip("/")
        else:
            bucket, prefix = raw_dest, ""
        bucket = bucket.strip()
        if not bucket:
            raise ValueError(f"Invalid S3 destination {destination!r}; bucket is empty.")
        url = f"s3://{bucket}/{prefix}/" if prefix else f"s3://{bucket}/"

        with tempfile.TemporaryDirectory(prefix="wsp-s3-stage-") as tmp:
            stage_dir = Path(tmp)
            staged, _card = _stage_bundle(
                cartridge_path,
                stage_dir,
                destination=url.rstrip("/"),
                scorecard=scorecard,
                recipe=recipe,
                generate_card=generate_card,
            )
            keys = tuple(f"{prefix}/{p.name}" if prefix else p.name for p in staged)
            if dry_run:
                return PublishResult(
                    provider=self.provider_name,
                    destination=f"{bucket}/{prefix}" if prefix else bucket,
                    url=url,
                    files=keys,
                    dry_run=True,
                    metadata={"endpoint_url": endpoint_url, "region": region},
                )

            s3_client = client
            if s3_client is None:
                try:
                    import boto3
                except ImportError as exc:
                    raise ImportError(
                        "Install boto3 (`pip install 'wsp-workbench[s3]'`) to push to S3."
                    ) from exc
                s3_client = boto3.client(
                    "s3",
                    endpoint_url=endpoint_url or None,
                    region_name=region or None,
                )

            for fpath, key in zip(staged, keys, strict=True):
                with fpath.open("rb") as fh:
                    s3_client.upload_fileobj(
                        fh,
                        bucket,
                        key,
                        ExtraArgs={"ContentType": _guess_content_type(fpath)},
                    )
            return PublishResult(
                provider=self.provider_name,
                destination=f"{bucket}/{prefix}" if prefix else bucket,
                url=url,
                files=keys,
                dry_run=False,
                metadata={"endpoint_url": endpoint_url, "region": region},
            )


_PUBLISHERS: dict[str, CartridgePublisher] = {
    "hf": HuggingFacePublisher(),
    "github": GitHubReleasePublisher(),
    "s3": S3Publisher(),
}


def register_publisher(publisher: CartridgePublisher) -> None:
    """Register a custom `CartridgePublisher` backend."""
    _PUBLISHERS[publisher.provider_name.lower()] = publisher


def get_publisher(provider: str) -> CartridgePublisher:
    """Look up a registered publisher by short name (`hf`, `github`, `s3`)."""
    norm = _SCHEME_MAP.get(provider.lower(), provider.lower())
    if norm not in _PUBLISHERS:
        raise ValueError(
            f"Unknown publisher {provider!r}; available: {sorted(_PUBLISHERS)}."
        )
    return _PUBLISHERS[norm]


def publish_cartridge(
    cartridge_path: Path | str,
    target: str,
    *,
    provider: str = "",
    **kwargs: Any,
) -> PublishResult:
    """Resolve `target` (URI or bare destination + `provider`) and publish a cartridge."""
    resolved_provider, dest = parse_publish_target(target, explicit_provider=provider)
    publisher = get_publisher(resolved_provider)
    return publisher.publish(cartridge_path, dest, **kwargs)
