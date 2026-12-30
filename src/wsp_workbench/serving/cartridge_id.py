"""Canonical cartridge slug, content hashing, and LoRA name derivation."""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

ALLOWED_CARTRIDGE_FILES: frozenset[str] = frozenset(
    {
        "adapter_model.safetensors",
        "adapter_config.json",
        "wsp_metadata.json",
        "scorecard.json",
        "README.md",
    }
)


@dataclass(frozen=True)
class CartridgeIdentity:
    """Canonical serving identity derived from a route name and cartridge contents."""

    route_name: str
    lora_name: str
    digest: str


def safe_slug(value: str, max_len: int = 48) -> str:
    """Normalize an arbitrary route or slug string into a safe bounded identifier."""
    cleaned = re.sub(r"[^a-zA-Z0-9._-]+", "-", value).strip("-._")
    return cleaned[:max_len].rstrip("-._") or "cartridge"


def hash_cartridge_dir(root: Path) -> str:
    """Compute a deterministic SHA-256 digest over allowlisted cartridge files."""
    h = hashlib.sha256()
    for name in sorted(ALLOWED_CARTRIDGE_FILES):
        fp = root / name
        if not fp.is_file():
            continue
        h.update(name.encode("utf-8"))
        h.update(b"\0")
        with fp.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1024 * 1024), b""):
                h.update(chunk)
    return h.hexdigest()


def format_lora_name(route_name: str, digest: str) -> str:
    """Build the canonical loaded LoRA name (`<safe_slug>-<digest[:8]>`) for a route and digest."""
    return f"{safe_slug(route_name)}-{digest[:8]}"


def derive_cartridge_identity(route_name: str, cartridge_dir: Path) -> CartridgeIdentity:
    """Hash a cartridge directory and return its canonical `CartridgeIdentity`."""
    digest = hash_cartridge_dir(cartridge_dir)
    return CartridgeIdentity(
        route_name=route_name,
        lora_name=format_lora_name(route_name, digest),
        digest=digest,
    )
