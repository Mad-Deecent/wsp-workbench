"""Unit tests for canonical cartridge identity (`wsp_workbench.serving.cartridge_id`)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from wsp_workbench.serving.cartridge_id import (
    ALLOWED_CARTRIDGE_FILES,
    CartridgeIdentity,
    derive_cartridge_identity,
    format_lora_name,
    hash_cartridge_dir,
    safe_slug,
)
from wsp_workbench.serving.proxy import CartridgeResolver, RouteSpec
from wsp_workbench.serving.steward import _try_expected_lora_name


def _write_cartridge(root: Path, marker: str = "v1") -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "adapter_model.safetensors").write_bytes(b"fake-safetensors-" + marker.encode("utf-8"))
    (root / "adapter_config.json").write_text(
        json.dumps({"r": 4, "lora_alpha": 4, "marker": marker}),
        encoding="utf-8",
    )
    return root


def test_safe_slug_normalization_truncation_and_fallback() -> None:
    assert safe_slug("role/coding:v1") == "role-coding-v1"
    assert safe_slug("///...___---") == "cartridge"
    assert safe_slug("") == "cartridge"
    assert safe_slug("a" * 60, max_len=12) == "a" * 12
    assert safe_slug("abc---def", max_len=5) == "abc"


def test_hash_cartridge_dir_ignores_non_allowlisted_files(tmp_path: Path) -> None:
    c1 = _write_cartridge(tmp_path / "c1", "same")
    c2 = _write_cartridge(tmp_path / "c2", "same")
    (c2 / "untracked.tmp").write_text("ignored", encoding="utf-8")
    assert "untracked.tmp" not in ALLOWED_CARTRIDGE_FILES
    assert hash_cartridge_dir(c1) == hash_cartridge_dir(c2)

    (c2 / "README.md").write_text("allowlisted change", encoding="utf-8")
    assert hash_cartridge_dir(c1) != hash_cartridge_dir(c2)


def test_derive_cartridge_identity_matches_resolver_and_steward(tmp_path: Path) -> None:
    cart_dir = _write_cartridge(tmp_path / "cart", "alpha")
    ident = derive_cartridge_identity("role/coding", cart_dir)
    assert isinstance(ident, CartridgeIdentity)
    # Pinned backward-compatibility fixture guarding hash ordering and framing.
    assert ident.digest == "418c83dd18663695c6ceead17e64d6a8ecf60fc57ef5c240caf7f090a0b1de72"
    assert ident.lora_name == "role-coding-418c83dd"
    assert ident.lora_name == format_lora_name("role/coding", ident.digest)

    resolver = CartridgeResolver(
        cache_dir=tmp_path / "cache",
        allowed_local_roots=(tmp_path,),
    )
    resolved = resolver.resolve(RouteSpec(name="role/coding", path=str(cart_dir)))
    assert resolved.lora_name == ident.lora_name
    assert resolved.content_hash == ident.digest

    assert _try_expected_lora_name("role/coding", cart_dir) == ident.lora_name


def test_hash_cartridge_dir_propagates_oserror_on_unreadable_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cart_dir = _write_cartridge(tmp_path / "cart", "err")
    real_open = Path.open

    def _fail_open(self: Path, *args, **kwargs):
        if self.name == "adapter_model.safetensors":
            raise PermissionError("simulated unreadable file")
        return real_open(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", _fail_open)
    with pytest.raises(PermissionError, match="unreadable"):
        derive_cartridge_identity("role/coding", cart_dir)
