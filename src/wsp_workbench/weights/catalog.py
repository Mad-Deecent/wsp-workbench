"""Pluggable local, GitHub, and static HTTPS recipe catalog resolution."""
from __future__ import annotations

import json
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import yaml

from wsp_workbench.weights.schema import RecipeSpec, ScorecardSpec, load_recipe, load_scorecard

CATALOG_SCHEMA_VERSION = "wsp-catalog/v1"
Fetcher = Callable[[str], str]


@dataclass(frozen=True)
class CatalogEntry:
    slug: str
    recipe_path: Path | None
    scorecard_path: Path | None
    recipe: RecipeSpec
    scorecard: ScorecardSpec | None
    source_uri: str = ""


def find_recipes_root() -> Path:
    """Locate bundled recipes/ either inside the wheel package or repo checkout root."""
    pkg_file = Path(__file__).resolve()
    candidates = [
        pkg_file.parent.parent / "recipes",
        pkg_file.parents[3] / "recipes",
    ]
    for c in candidates:
        if c.is_dir():
            return c
    return pkg_file.parent.parent / "recipes"


def _fetch_text_url(url: str, *, timeout_s: float = 15.0) -> str:
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in ("http", "https"):
        raise ValueError(f"Unsupported catalog URL scheme {parsed.scheme!r} in {url!r}; only http/https allowed.")
    req = urllib.request.Request(url, headers={"User-Agent": "wsp-workbench/0.4.0"})
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return resp.read().decode("utf-8")


def _parse_recipe_text(text: str, source_uri: str) -> RecipeSpec:
    raw = json.loads(text) if source_uri.lower().endswith(".json") else yaml.safe_load(text)
    return RecipeSpec.model_validate(raw)


def _parse_scorecard_text(text: str) -> ScorecardSpec:
    return ScorecardSpec.model_validate(json.loads(text))


def _is_not_found(exc: Exception) -> bool:
    if isinstance(exc, FileNotFoundError):
        return True
    if isinstance(exc, urllib.error.HTTPError) and exc.code == 404:
        return True
    return False


def _sibling_scorecard_url(recipe_url: str) -> str:
    base = recipe_url.rsplit("/", 1)[0] if "/" in recipe_url else recipe_url
    return f"{base}/scorecard.json"


def _parse_github_shorthand(spec: str) -> tuple[str, str]:
    # Format: github:owner/repo[@ref][:subdir]
    body = spec[len("github:") :].strip().lstrip("/")
    subdir = "recipes"
    if ":" in body:
        body, raw_sub = body.split(":", 1)
        subdir = raw_sub.strip().strip("/") or "recipes"
    ref = "main"
    if "@" in body:
        body, raw_ref = body.split("@", 1)
        ref = raw_ref.strip() or "main"
    parts = [p for p in body.strip("/").split("/") if p]
    if len(parts) != 2:
        raise ValueError(
            f"Invalid GitHub catalog shorthand {spec!r}; expected github:owner/repo[@ref][:subdir]."
        )
    owner, repo = parts
    return ("remote_base", f"https://raw.githubusercontent.com/{owner}/{repo}/{ref}/{subdir}")


def parse_catalog_url_or_shorthand(spec: str) -> tuple[str, str]:
    """Classify a catalog specifier into (kind, normalized_location)."""
    raw = spec.strip()
    if raw.startswith("github:"):
        return _parse_github_shorthand(raw)

    parsed = urllib.parse.urlparse(raw)
    if parsed.scheme == "file":
        return ("local", urllib.parse.unquote(parsed.path))

    if parsed.scheme in ("http", "https"):
        host = parsed.netloc.lower()
        path = parsed.path.rstrip("/")
        if host in ("github.com", "www.github.com"):
            segs = [s for s in path.split("/") if s]
            if len(segs) >= 2:
                owner, repo = segs[0], segs[1].removesuffix(".git")
                if len(segs) >= 4 and segs[2] == "tree":
                    ref = segs[3]
                    subdir = "/".join(segs[4:]) or "recipes"
                    return ("remote_base", f"https://raw.githubusercontent.com/{owner}/{repo}/{ref}/{subdir}")
                if len(segs) == 2:
                    return ("remote_base", f"https://raw.githubusercontent.com/{owner}/{repo}/main/recipes")
        lower_path = path.lower()
        if lower_path.endswith(".json"):
            return ("remote_index", raw)
        if lower_path.endswith((".yaml", ".yml")):
            return ("remote_recipe", raw)
        return ("remote_base", raw.rstrip("/"))

    if parsed.scheme and len(parsed.scheme) > 1 and not Path(raw).exists():
        raise ValueError(
            f"Unsupported catalog scheme {parsed.scheme!r} in {raw!r}; "
            "use a local path, github:owner/repo[@ref][:subdir], or http(s):// URL."
        )
    return ("local", raw)


def _load_local_recipe_file(rp: Path) -> CatalogEntry:
    recipe = load_recipe(rp)
    sc_path = rp.parent / "scorecard.json"
    sc = load_scorecard(sc_path) if sc_path.exists() else None
    return CatalogEntry(
        slug=recipe.slug,
        recipe_path=rp,
        scorecard_path=sc_path if sc_path.exists() else None,
        recipe=recipe,
        scorecard=sc,
        source_uri=str(rp),
    )


def _load_local_index(index_path: Path) -> list[CatalogEntry]:
    doc = json.loads(index_path.read_text(encoding="utf-8"))
    if doc.get("schema_version") != CATALOG_SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported catalog index schema_version {doc.get('schema_version')!r} in {index_path}; "
            f"expected {CATALOG_SCHEMA_VERSION!r}."
        )
    entries: list[CatalogEntry] = []
    for item in doc.get("recipes") or []:
        rel_recipe = str(item["recipe"])
        rp = Path(rel_recipe)
        if not rp.is_absolute():
            rp = (index_path.parent / rp).resolve()
        recipe = load_recipe(rp)
        sc_path: Path | None = None
        sc: ScorecardSpec | None = None
        if item.get("scorecard"):
            cand = Path(str(item["scorecard"]))
            sc_path = cand if cand.is_absolute() else (index_path.parent / cand).resolve()
            if sc_path.exists():
                sc = load_scorecard(sc_path)
            else:
                sc_path = None
        else:
            sib = rp.parent / "scorecard.json"
            if sib.exists():
                sc_path = sib
                sc = load_scorecard(sib)
        entries.append(
            CatalogEntry(
                slug=recipe.slug,
                recipe_path=rp,
                scorecard_path=sc_path,
                recipe=recipe,
                scorecard=sc,
                source_uri=str(rp),
            )
        )
    return entries


@dataclass(frozen=True)
class CatalogSource:
    """Unified source for local directories, catalog.json indexes, GitHub repos, or HTTPS URLs."""

    kind: str  # "local" | "remote_base" | "remote_index" | "remote_recipe"
    location: str
    fetcher: Fetcher = _fetch_text_url

    @classmethod
    def from_spec(
        cls,
        spec: str | Path | CatalogSource | None = None,
        *,
        fetcher: Fetcher | None = None,
    ) -> CatalogSource:
        fn = fetcher or _fetch_text_url
        if isinstance(spec, cls):
            return cls(kind=spec.kind, location=spec.location, fetcher=fetcher or spec.fetcher)
        if spec is None or str(spec).strip() in ("", "bundled", "default"):
            return cls(kind="local", location=str(find_recipes_root()), fetcher=fn)
        kind, location = parse_catalog_url_or_shorthand(str(spec))
        return cls(kind=kind, location=location, fetcher=fn)

    def _fetch_remote_recipe(self, recipe_url: str, scorecard_url: str | None = None) -> CatalogEntry:
        recipe_text = self.fetcher(recipe_url)
        recipe = _parse_recipe_text(recipe_text, recipe_url)
        sc: ScorecardSpec | None = None
        sc_uri = scorecard_url or _sibling_scorecard_url(recipe_url)
        try:
            sc_text = self.fetcher(sc_uri)
            sc = _parse_scorecard_text(sc_text)
        except Exception as exc:
            if not _is_not_found(exc):
                raise
        return CatalogEntry(
            slug=recipe.slug,
            recipe_path=None,
            scorecard_path=None,
            recipe=recipe,
            scorecard=sc,
            source_uri=recipe_url,
        )

    def _list_remote_index(self, index_url: str) -> list[CatalogEntry]:
        doc = json.loads(self.fetcher(index_url))
        if doc.get("schema_version") != CATALOG_SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported catalog index schema_version {doc.get('schema_version')!r} at {index_url}; "
                f"expected {CATALOG_SCHEMA_VERSION!r}."
            )
        entries: list[CatalogEntry] = []
        for item in doc.get("recipes") or []:
            recipe_url = urllib.parse.urljoin(index_url, str(item["recipe"]))
            sc_url = (
                urllib.parse.urljoin(index_url, str(item["scorecard"]))
                if item.get("scorecard")
                else _sibling_scorecard_url(recipe_url)
            )
            entries.append(self._fetch_remote_recipe(recipe_url, sc_url))
        return entries

    def list_entries(self) -> list[CatalogEntry]:
        if self.kind == "local":
            root = Path(self.location)
            if root.is_file():
                if root.suffix.lower() == ".json":
                    return _load_local_index(root)
                if root.suffix.lower() in (".yaml", ".yml"):
                    return [_load_local_recipe_file(root)]
                return []
            if not root.is_dir():
                return []
            return [_load_local_recipe_file(rp) for rp in sorted(root.rglob("recipe.yaml"))]
        if self.kind == "remote_recipe":
            return [self._fetch_remote_recipe(self.location)]
        if self.kind == "remote_index":
            return self._list_remote_index(self.location)
        if self.kind == "remote_base":
            return self._list_remote_index(f"{self.location.rstrip('/')}/catalog.json")
        raise ValueError(f"Unknown CatalogSource kind: {self.kind!r}")

    def resolve(self, slug_or_ref: str | Path) -> CatalogEntry:
        raw = str(slug_or_ref).strip()
        p = Path(raw)
        if p.exists():
            rp = p / "recipe.yaml" if p.is_dir() else p
            return _load_local_recipe_file(rp)

        parsed = urllib.parse.urlparse(raw)
        if parsed.scheme in ("http", "https"):
            return self._fetch_remote_recipe(raw)

        slug = raw.rstrip("/")
        if self.kind == "remote_base":
            direct_url = f"{self.location.rstrip('/')}/{slug}/recipe.yaml"
            try:
                return self._fetch_remote_recipe(direct_url)
            except Exception as exc:
                if not _is_not_found(exc):
                    raise

        entries = self.list_entries()
        for entry in entries:
            tail = entry.slug.split("/")[-1]
            parent_name = entry.recipe_path.parent.name if entry.recipe_path is not None else tail
            if entry.slug == slug or parent_name == slug or tail == slug:
                return entry
        available = ", ".join(e.slug for e in entries)
        raise FileNotFoundError(
            f"Recipe {slug_or_ref!r} not found in catalog {self.location!r}. "
            f"Available: {available or '(none)'}"
        )


def _as_source(
    recipes_root: Path | None = None,
    catalog: str | Path | CatalogSource | None = None,
) -> CatalogSource:
    if catalog is not None:
        return CatalogSource.from_spec(catalog)
    if recipes_root is not None:
        return CatalogSource.from_spec(recipes_root)
    return CatalogSource.from_spec(None)


def list_catalog_recipes(
    recipes_root: Path | None = None,
    *,
    catalog: str | Path | CatalogSource | None = None,
) -> list[CatalogEntry]:
    return _as_source(recipes_root, catalog).list_entries()


def resolve_recipe_ref(
    slug_or_path: str | Path,
    recipes_root: Path | None = None,
    *,
    catalog: str | Path | CatalogSource | None = None,
) -> CatalogEntry:
    return _as_source(recipes_root, catalog).resolve(slug_or_path)


def validate_recipe_bundle(
    recipe_path: Path | str,
    scorecard_path: Path | str | None = None,
    require_scorecard_gates: bool = False,
    *,
    catalog: str | Path | CatalogSource | None = None,
) -> tuple[RecipeSpec, ScorecardSpec | None, list[str]]:
    entry = resolve_recipe_ref(recipe_path, catalog=catalog)
    sc = load_scorecard(scorecard_path) if scorecard_path else entry.scorecard
    gate_failures: list[str] = []
    if sc is not None:
        gate_failures = sc.verify_scorecard_gates(entry.recipe)
    elif require_scorecard_gates:
        gate_failures = ["Missing scorecard.json (required for scorecard gates)."]
    if require_scorecard_gates and gate_failures:
        raise ValueError("Scorecard gate failures: " + "; ".join(gate_failures))
    return entry.recipe, sc, gate_failures
