"""Unit tests for the deepened `wsp_workbench.serving.routes` module."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest
import yaml

from wsp_workbench.serving.cartridge_id import format_lora_name
from wsp_workbench.serving.routes import (
    BackendConfig,
    CartridgeSecurityError,
    ProxyConfig,
    RouteSpec,
    derive_hf_passthrough_identity,
    is_hf_uri,
    is_local_path,
    load_proxy_config,
    normalize_route_uri,
    parse_hf_passthrough_repo_id,
    serialize_proxy_config,
)


def test_uri_and_local_path_classification() -> None:
    assert is_hf_uri("hf://org/repo") is True
    assert is_hf_uri("HF://org/repo") is True
    assert is_hf_uri("huggingface://org/repo") is True
    assert is_hf_uri("https://example.com/model") is False
    assert is_hf_uri("plain-recipe") is False

    assert is_local_path("/abs/dir") is True
    assert is_local_path("./rel/dir") is True
    assert is_local_path("../rel/dir") is True
    assert is_local_path("hf://org/repo") is False
    assert is_local_path("recipes/math.yaml") is False

    assert normalize_route_uri(None) == ""
    assert normalize_route_uri("   ") == ""
    assert normalize_route_uri("  hf://org/repo ") == "  hf://org/repo "
    assert normalize_route_uri("  https://example.com/x  ") == "https://example.com/x"


def test_parse_and_derive_hf_passthrough_identity() -> None:
    assert parse_hf_passthrough_repo_id("hf://org/repo") == "org/repo"
    assert parse_hf_passthrough_repo_id("huggingface://org/repo") == "org/repo"

    repo_id, digest, lora_name = derive_hf_passthrough_identity("role/coding", "hf://org/repo")
    expected_digest = hashlib.sha256(b"hf-passthrough:org/repo").hexdigest()
    assert repo_id == "org/repo"
    assert digest == expected_digest
    assert lora_name == format_lora_name("role/coding", expected_digest)

    for bad in (
        "hf://org/repo ",
        "hf://org/repo@main",
        "hf://org/repo/extra",
        "hf://org/repo?x=1",
        "hf://org/..",
        "https://example.com/org/repo",
    ):
        with pytest.raises(CartridgeSecurityError):
            parse_hf_passthrough_repo_id(bad)


def test_serialize_and_load_proxy_config_round_trip(tmp_path: Path) -> None:
    cfg = ProxyConfig(
        base_model="Qwen/Qwen3-8B",
        max_loras_per_backend=4,
        enforce_declared_routes=True,
        backends=(
            BackendConfig(
                url="http://127.0.0.1:8000/v1",
                api_key="sk-test",
                max_loras=4,
                timeout_s=360.0,
                remote_hf_passthrough=True,
            ),
        ),
        routes={
            "role/coding": RouteSpec(name="role/coding", uri="hf://org/repo", mutable=False),
            "role/math": RouteSpec(name="role/math", recipe="recipes/math.yaml", mutable=True),
            "role/local": RouteSpec(name="role/local", path=str(tmp_path / "local"), mutable=None),
        },
    )
    out = serialize_proxy_config(cfg)
    assert out["enforce_declared_routes"] is True
    assert out["backends"][0]["timeout_s"] == 360.0
    assert out["routes"]["role/coding"] == {"uri": "hf://org/repo", "mutable": False}
    assert out["routes"]["role/math"] == {"recipe": "recipes/math.yaml", "mutable": True}
    assert out["routes"]["role/local"] == {"path": str(tmp_path / "local")}

    cfg_path = tmp_path / "routes.yaml"
    cfg_path.write_text(yaml.safe_dump(out), encoding="utf-8")
    loaded = load_proxy_config(cfg_path)
    assert loaded == cfg


def test_load_proxy_config_preserves_hf_uri_whitespace_for_rejection(tmp_path: Path) -> None:
    cfg_path = tmp_path / "routes.yaml"
    cfg_path.write_text(
        yaml.safe_dump(
            {
                "base_model": "Qwen/Qwen3-8B",
                "backends": ["http://127.0.0.1:8000/v1"],
                "routes": {"role/coding": {"uri": "hf://org/repo "}},
            }
        ),
        encoding="utf-8",
    )
    loaded = load_proxy_config(cfg_path)
    assert loaded.routes["role/coding"].uri == "hf://org/repo "
    with pytest.raises(CartridgeSecurityError):
        parse_hf_passthrough_repo_id(loaded.routes["role/coding"].uri)


def test_proxy_reexports_routes_types() -> None:
    from wsp_workbench.serving import proxy

    assert proxy.BackendConfig is BackendConfig
    assert proxy.RouteSpec is RouteSpec
    assert proxy.ProxyConfig is ProxyConfig
    assert proxy.CartridgeSecurityError is CartridgeSecurityError
    assert proxy.load_proxy_config is load_proxy_config
