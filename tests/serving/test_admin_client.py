"""Unit tests for CartridgeAdminClient seam, resolve_donor_bases, and steward wiring."""
from __future__ import annotations

import contextlib
import http.server
import io
import json
import struct
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any

import pytest

from wsp_workbench.cli import main as wsp_main
from wsp_workbench.serving.admin_client import (
    CartridgeAdminClient,
    HttpCartridgeAdminClient,
    InMemoryCartridgeAdminClient,
    validate_swap_response,
)
from wsp_workbench.serving.cartridge_id import derive_cartridge_identity
from wsp_workbench.serving.steward import CanaryResult, LiveRecipeSteward
from wsp_workbench.weights.schema import BaseModelSpec, DonorSpec, RecipeSpec, save_recipe


def _write_minimal_safetensors(path: Path) -> None:
    """Write a valid minimal 2x2 float32 safetensors file without requiring torch."""
    header = json.dumps(
        {
            "base_model.model.layers.0.lora_A.weight": {
                "dtype": "F32",
                "shape": [2, 2],
                "data_offsets": [0, 16],
            }
        }
    ).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(header)) + header + b"\x00" * 16)


class _SwapHandlerServer:
    """In-process HTTP server recording `/admin/swap` requests and returning scripted responses."""

    def __init__(self) -> None:
        self.requests: list[dict[str, Any]] = []
        self.next_status = 200
        self.next_body: bytes = b"{}"
        self.next_content_type = "application/json"
        outer = self

        class _Handler(http.server.BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length) if length > 0 else b""
                parsed = None
                with contextlib.suppress(UnicodeDecodeError, json.JSONDecodeError):
                    parsed = json.loads(raw.decode("utf-8"))
                outer.requests.append(
                    {
                        "path": self.path,
                        "headers": dict(self.headers.items()),
                        "raw": raw,
                        "json": parsed,
                    }
                )
                self.send_response(outer.next_status)
                self.send_header("Content-Type", outer.next_content_type)
                self.send_header("Content-Length", str(len(outer.next_body)))
                self.end_headers()
                self.wfile.write(outer.next_body)

            def log_message(self, _format: str, *_args: Any) -> None:
                return

        self._server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self.port = self._server.server_address[1]
        self.base_url = f"http://127.0.0.1:{self.port}"
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    def set_json(self, body: Any, *, status: int = 200) -> None:
        self.next_status = status
        self.next_content_type = "application/json"
        self.next_body = json.dumps(body).encode("utf-8")

    def set_raw(self, body: bytes, *, status: int = 200, content_type: str = "text/plain") -> None:
        self.next_status = status
        self.next_content_type = content_type
        self.next_body = body

    def __enter__(self) -> _SwapHandlerServer:
        self._thread.start()
        return self

    def __exit__(self, *_args: Any) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=5.0)


def _make_sample_recipe(donor_name: str = "donor-a") -> RecipeSpec:
    return RecipeSpec(
        slug="unit/admin-seam",
        title="Admin seam test",
        description="Unit test recipe",
        base_model=BaseModelSpec(model_id="mock/base", arch="qwen2", num_layers=2),
        max_rank=4,
        global_alpha=1.0,
        donors=[
            DonorSpec(
                name=donor_name,
                model_id=f"mock/{donor_name}",
                weight=0.5,
                band_weights={"0:4": 1.0},
            )
        ],
    )


def _make_dummy_cartridge(path: Path, *, marker: str) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    _write_minimal_safetensors(path / "adapter_model.safetensors")
    (path / "adapter_config.json").write_text(
        json.dumps({"r": 2, "lora_alpha": 2, "marker": marker}),
        encoding="utf-8",
    )
    return path


def _expected_lora(route: str, cartridge_dir: Path) -> str:
    return derive_cartridge_identity(route, cartridge_dir).lora_name


def test_admin_client_module_has_no_heavy_deps() -> None:
    admin_file = Path(__file__).resolve().parents[2] / "src" / "wsp_workbench" / "serving" / "admin_client.py"
    code = (
        "import importlib.util, sys; "
        f"spec = importlib.util.spec_from_file_location('admin_client_iso', {str(admin_file)!r}); "
        "mod = importlib.util.module_from_spec(spec); "
        "spec.loader.exec_module(mod); "
        "assert 'torch' not in sys.modules, 'torch imported'; "
        "assert 'numpy' not in sys.modules, 'numpy imported'"
    )
    res = subprocess.run([sys.executable, "-I", "-B", "-c", code], capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"stderr={res.stderr}\nstdout={res.stdout}"


def test_http_cartridge_admin_client_swap_modes_and_auth(tmp_path: Path) -> None:
    cart_dir = _make_dummy_cartridge(tmp_path / "c1", marker="v1")
    with _SwapHandlerServer() as srv:
        client = HttpCartridgeAdminClient(f"{srv.base_url}/", admin_token="secret-tok", timeout_s=5.0)
        assert isinstance(client, CartridgeAdminClient)

        # 0) Missing required expected_lora_name fails BEFORE sending any HTTP request.
        with pytest.raises(ValueError, match="expected_lora_name"):
            client.swap("coder", path=cart_dir)
        with pytest.raises(ValueError, match="expected_lora_name"):
            client.swap("coder", path=cart_dir, expected_lora_name="   ")
        with pytest.raises(ValueError, match="expected_lora_name"):
            client.swap("coder", path=cart_dir, require_lora_name=False, allow_unchanged=True)
        assert srv.requests == []

        # 1) Local path swap sends resolved path and Bearer token.
        srv.set_json({"swapped": True, "route": "coder", "new_lora": "coder-abc123"})
        res_path = client.swap("coder", path=cart_dir, expected_lora_name="coder-abc123")
        assert res_path["new_lora"] == "coder-abc123"
        req0 = srv.requests[-1]
        assert req0["path"] == "/admin/swap"
        assert req0["headers"].get("Authorization") == "Bearer secret-tok"
        assert req0["headers"].get("Content-Type") == "application/json"
        assert req0["headers"].get("Content-Length") == str(len(req0["raw"]))
        assert req0["json"] == {"route": "coder", "path": str(cart_dir.resolve())}

        # 2) Remote hf:// URI swap.
        srv.set_json({"swapped": True, "route": "coder", "new_lora": "coder-hf1"})
        res_uri = client.swap("coder", uri="hf://org/repo", expected_lora_name="coder-hf1")
        assert res_uri["swapped"] is True
        assert srv.requests[-1]["json"] == {"route": "coder", "uri": "hf://org/repo"}

        # 3) Recipe swap (preserves catalog slug without resolving as path).
        srv.set_json({"swapped": True, "route": "coder", "new_lora": "coder-rec1"})
        res_rec = client.swap("coder", recipe="org/recipe-r8", expected_lora_name="coder-rec1")
        assert res_rec["swapped"] is True
        assert srv.requests[-1]["json"] == {"route": "coder", "recipe": "org/recipe-r8"}

        # 4) Unchanged allowed vs disallowed.
        srv.set_json({"swapped": False, "reason": "unchanged", "route": "coder", "lora_name": "coder-base"})
        res_unch = client.swap(
            "coder",
            path=cart_dir,
            expected_lora_name="coder-base",
            allow_unchanged=True,
        )
        assert res_unch["reason"] == "unchanged"
        with pytest.raises(RuntimeError, match="did not apply"):
            client.swap("coder", path=cart_dir, expected_lora_name="coder-base", allow_unchanged=False)

        # 5) Response validation failures: route mismatch, new_lora mismatch, missing new_lora.
        srv.set_json({"swapped": True, "route": "other", "new_lora": "coder-x"})
        with pytest.raises(RuntimeError, match="route mismatch"):
            client.swap("coder", path=cart_dir, expected_lora_name="coder-x")

        srv.set_json({"swapped": True, "route": "coder", "new_lora": "coder-wrong"})
        with pytest.raises(RuntimeError, match="new_lora mismatch"):
            client.swap("coder", path=cart_dir, expected_lora_name="coder-right")

        srv.set_json({"swapped": True, "route": "coder"})
        with pytest.raises(RuntimeError, match="missing required 'new_lora'"):
            client.swap("coder", path=cart_dir, expected_lora_name="coder-right")

        # 6) HTTP 400 and 500 errors raise RuntimeError with status code.
        srv.set_json({"error": {"message": "bad payload"}}, status=400)
        with pytest.raises(RuntimeError, match="HTTP 400"):
            client.swap("coder", path=cart_dir, expected_lora_name="coder-x")

        srv.set_json({"error": {"message": "boom"}}, status=500)
        with pytest.raises(RuntimeError, match="HTTP 500"):
            client.swap("coder", path=cart_dir, expected_lora_name="coder-x")

        # 7) Non-JSON response raises RuntimeError.
        srv.set_raw(b"not-json-at-all", status=200, content_type="text/plain")
        with pytest.raises(RuntimeError, match="non-JSON"):
            client.swap("coder", path=cart_dir, expected_lora_name="coder-x")

        # 8) Route whitespace is normalized before dispatch and response validation.
        srv.set_json({"swapped": True, "route": "coder", "new_lora": "coder-ws"})
        res_ws = client.swap("  coder  ", path=cart_dir, expected_lora_name="coder-ws")
        assert res_ws["route"] == "coder"
        assert srv.requests[-1]["json"]["route"] == "coder"

        # 9) No Authorization header sent when token is empty.
        no_tok = HttpCartridgeAdminClient(srv.base_url)
        srv.set_json({"swapped": True, "route": "coder", "new_lora": "coder-nt"})
        no_tok.swap("coder", path=cart_dir, expected_lora_name="coder-nt")
        assert "Authorization" not in srv.requests[-1]["headers"]


def test_in_memory_cartridge_admin_client_contract_and_validation(tmp_path: Path) -> None:
    cart_dir = _make_dummy_cartridge(tmp_path / "c1", marker="v1")
    client = InMemoryCartridgeAdminClient()
    assert isinstance(client, CartridgeAdminClient)

    # Exactly one of path / uri / recipe is required.
    with pytest.raises(ValueError, match="Exactly one"):
        client.swap("coder")
    with pytest.raises(ValueError, match="Exactly one"):
        client.swap("coder", path=cart_dir, uri="hf://org/repo")
    with pytest.raises(ValueError, match="Exactly one"):
        client.swap("coder", uri="hf://org/repo", recipe="org/r1")
    with pytest.raises(ValueError, match="non-empty"):
        client.swap("   ", path=cart_dir)
    with pytest.raises(ValueError, match="non-empty"):
        client.swap("coder", uri="   ", expected_lora_name="coder-v1")
    with pytest.raises(ValueError, match="expected_lora_name"):
        client.swap("coder", path=cart_dir)
    with pytest.raises(ValueError, match="expected_lora_name"):
        client.swap("coder", path=cart_dir, expected_lora_name="  ")
    with pytest.raises(ValueError, match="expected_lora_name"):
        client.swap("coder", path=cart_dir, require_lora_name=False, allow_unchanged=True)
    assert client.calls == []

    # Scripted queue: dict, callable, bad dict (enforces validate_swap_response), exception.
    client.queue_response({"swapped": True, "route": "coder", "new_lora": "coder-v1"})
    client.queue_response(
        lambda route, *, expected_lora_name, **_kw: {
            "swapped": False,
            "reason": "unchanged",
            "route": route,
            "lora_name": expected_lora_name,
        }
    )
    client.queue_response({"swapped": True, "route": "wrong", "new_lora": "coder-v2"})
    client.queue_response(ConnectionError("proxy down"))

    r1 = client.swap("coder", path=cart_dir, expected_lora_name="coder-v1")
    assert r1["new_lora"] == "coder-v1"

    r2 = client.swap("coder", recipe="org/rec", expected_lora_name="coder-v1", allow_unchanged=True)
    assert r2["reason"] == "unchanged"

    with pytest.raises(RuntimeError, match="route mismatch"):
        client.swap("coder", uri="hf://org/repo", expected_lora_name="coder-v2")

    with pytest.raises(ConnectionError, match="proxy down"):
        client.swap("coder", path=cart_dir, expected_lora_name="coder-v2")

    assert len(client.calls) == 4
    assert client.calls[0]["payload"] == {"route": "coder", "path": str(cart_dir.resolve())}
    assert client.calls[1]["payload"] == {"route": "coder", "recipe": "org/rec"}
    assert client.calls[2]["payload"] == {"route": "coder", "uri": "hf://org/repo"}

    # validate_swap_response also rejects require_lora_name=True without expected_lora_name.
    with pytest.raises(RuntimeError, match="expected lora_name"):
        validate_swap_response(
            {"swapped": True, "route": "coder", "new_lora": "coder-x"},
            expected_route="coder",
            expected_lora_name=None,
            require_lora_name=True,
        )


def test_resolve_donor_bases_rejects_decoys_and_honors_explicit(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    from wsp_workbench.weights.core import resolve_donor_bases

    recipe = _make_sample_recipe("alpha")
    bases = tmp_path / "bases"
    bases.mkdir()

    # Decoy 1: alphabetically earlier directory missing svd_basis.safetensors.
    (bases / "00-alpha-decoy").mkdir()
    # Decoy 2: file matching glob pattern.
    (bases / "01-alpha-file").write_text("not a dir", encoding="utf-8")
    # Decoy 3: svd_basis.safetensors is a directory, not a regular file.
    decoy_dir = bases / "02-alpha-dirbasis"
    (decoy_dir / "svd_basis.safetensors").mkdir(parents=True)

    # No valid match yet -> FileNotFoundError.
    with pytest.raises(FileNotFoundError, match="alpha"):
        resolve_donor_bases(recipe, bases)

    # Add real glob matches (sorted order chooses 10-alpha-real over 20-alpha-other).
    real_a = bases / "10-alpha-real"
    real_a.mkdir()
    (real_a / "svd_basis.safetensors").write_bytes(b"real-a")
    real_b = bases / "20-alpha-other"
    real_b.mkdir()
    (real_b / "svd_basis.safetensors").write_bytes(b"real-b")

    resolved = resolve_donor_bases(recipe, bases)
    assert resolved == {"alpha": real_a}

    # Direct match takes precedence over glob matches.
    direct = bases / "alpha"
    direct.mkdir()
    (direct / "svd_basis.safetensors").write_bytes(b"direct")
    assert resolve_donor_bases(recipe, bases) == {"alpha": direct}

    # Explicit override wins and skips checking bases_dir existence when all donors are covered.
    override = tmp_path / "custom-override"
    missing_bases = tmp_path / "does-not-exist"
    assert resolve_donor_bases(recipe, missing_bases, explicit={"alpha": str(override)}) == {
        "alpha": override
    }

    # Missing bases_dir raises FileNotFoundError when any donor is unresolved.
    with pytest.raises(FileNotFoundError, match="does not exist"):
        resolve_donor_bases(recipe, missing_bases)

    # File bases_dir raises NotADirectoryError when any donor is unresolved.
    bases_file = tmp_path / "not-a-dir"
    bases_file.write_text("file", encoding="utf-8")
    with pytest.raises(NotADirectoryError, match="not a directory"):
        resolve_donor_bases(recipe, bases_file)


def test_cli_build_bases_dir_skips_decoy_directory(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    from safetensors.torch import save_file

    from wsp_workbench.weights.core import cache_donor_basis

    g = torch.Generator().manual_seed(7)
    bw = {
        "model.embed_tokens.weight": torch.randn((8, 8), generator=g) * 0.1,
        "model.layers.0.self_attn.q_proj.weight": torch.randn((8, 8), generator=g) * 0.1,
    }
    dw = {k: v.clone() for k, v in bw.items()}
    dw["model.layers.0.self_attn.q_proj.weight"] += 0.02 * torch.randn((8, 8), generator=g)
    for name, weights in (("base", bw), ("donor", dw)):
        d = tmp_path / name
        d.mkdir()
        save_file(weights, str(d / "model.safetensors"))
        (d / "config.json").write_text(
            json.dumps({"model_type": "qwen2", "num_hidden_layers": 1}),
            encoding="utf-8",
        )

    bases = tmp_path / "bases"
    bases.mkdir()
    # Alphabetically earlier decoy directory with no svd_basis.safetensors.
    (bases / "00-d1-decoy").mkdir()
    cache_donor_basis(tmp_path / "base", tmp_path / "donor", bases / "99-d1-real", rank=2, device="cpu")

    recipe_path = tmp_path / "recipe.yaml"
    save_recipe(
        RecipeSpec(
            slug="unit/decoy-cli",
            title="CLI decoy test",
            description="Ensure wsp build skips decoy bases directories",
            base_model=BaseModelSpec(model_id=str(tmp_path / "base"), arch="qwen2", num_layers=1),
            max_rank=2,
            donors=[DonorSpec(name="d1", model_id=str(tmp_path / "donor"), band_weights={"0:2": 1.0})],
        ),
        recipe_path,
    )
    out_dir = tmp_path / "out"
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = wsp_main(
            [
                "weights",
                "build",
                str(recipe_path),
                "--bases-dir",
                str(bases),
                "--format",
                "peft",
                "--device",
                "cpu",
                "--out",
                str(out_dir),
            ]
        )
    assert rc == 0
    assert (out_dir / "adapter_model.safetensors").is_file()


def test_live_steward_with_in_memory_admin_client(tmp_path: Path) -> None:
    base = _make_sample_recipe()
    v1_dir = _make_dummy_cartridge(tmp_path / "v1", marker="v1")
    v1_lora = _expected_lora("coder", v1_dir)

    def _compile_stub(recipe: RecipeSpec, out_dir: Path) -> Path:
        return _make_dummy_cartridge(out_dir, marker=f"w={recipe.donors[0].weight}")

    def _ack_match_lora(route: str, *, path: Path | None = None, **_kw: Any) -> dict[str, Any]:
        assert path is not None
        return {"swapped": True, "route": route, "new_lora": _expected_lora(route, path)}

    # 1) Reject: canary does not beat baseline -> zero admin calls.
    rej_client = InMemoryCartridgeAdminClient(default_responder=_ack_match_lora)
    steward = LiveRecipeSteward(
        base_recipe=base,
        proxy_admin_url="http://127.0.0.1:8082",
        route_name="coder",
        report_dir=tmp_path / "reports",
        current_cartridge_path=v1_dir,
        compile_fn=_compile_stub,
        admin_client=rej_client,
        canary_fn=lambda _b, _c, _p: CanaryResult(baseline_score=0.8, candidate_score=0.6, guardrails_passed=True),
    )
    d_rej = steward.step({"metrics": ["score_delta"]})
    assert d_rej.decision == "rejected"
    assert d_rej.reason == "canary_did_not_beat_baseline"
    assert rej_client.calls == []
    rej_payload = json.loads(d_rej.report_path.read_text(encoding="utf-8"))
    assert set(rej_payload.keys()) >= {
        "decision",
        "reason",
        "version",
        "route",
        "baseline_sha256",
        "candidate_sha256",
        "candidate_path",
        "canary",
        "trigger",
        "timestamp",
    }

    # 2) Accept: promotes and bumps version.
    acc_client = InMemoryCartridgeAdminClient(default_responder=_ack_match_lora)
    acc_steward = LiveRecipeSteward(
        base_recipe=base,
        proxy_admin_url="http://127.0.0.1:8082",
        route_name="coder",
        report_dir=tmp_path / "reports_acc",
        current_cartridge_path=v1_dir,
        compile_fn=_compile_stub,
        admin_client=acc_client,
        canary_fn=lambda _b, _c, _p: CanaryResult(baseline_score=0.5, candidate_score=0.8, guardrails_passed=True),
    )
    d_acc = acc_steward.step({"metrics": ["score_delta"]})
    assert d_acc.decision == "accepted"
    assert d_acc.reason == "canary_passed"
    assert d_acc.version == 2
    assert len(acc_client.calls) == 1
    assert acc_client.calls[0]["allow_unchanged"] is False
    acc_payload = json.loads(d_acc.report_path.read_text(encoding="utf-8"))
    assert acc_payload["swap_result"]["new_lora"] == d_acc.swap_result["new_lora"]
    assert "rollback_ok" not in acc_payload

    # 3) Smoke fail -> rollback succeeds via idempotent unchanged response.
    rb_client = InMemoryCartridgeAdminClient(
        responses=[
            _ack_match_lora,
            {"swapped": False, "reason": "unchanged", "route": "coder", "lora_name": v1_lora},
        ]
    )
    rb_steward = LiveRecipeSteward(
        base_recipe=base,
        proxy_admin_url="http://127.0.0.1:8082",
        route_name="coder",
        report_dir=tmp_path / "reports_rb",
        current_cartridge_path=v1_dir,
        compile_fn=_compile_stub,
        admin_client=rb_client,
        smoke_fn=lambda _rt: False,
        canary_fn=lambda _b, _c, _p: CanaryResult(baseline_score=0.5, candidate_score=0.8, guardrails_passed=True),
    )
    d_rb = rb_steward.step({"metrics": ["truncation_rate"]})
    assert d_rb.decision == "rolled_back"
    assert d_rb.reason == "post_swap_smoke_failed"
    assert d_rb.rollback_ok is True
    assert rb_steward.suspended is False
    assert len(rb_client.calls) == 2
    assert rb_client.calls[1]["path"] == v1_dir
    assert rb_client.calls[1]["allow_unchanged"] is True

    # 4) Smoke fail + rollback failure -> rollback_failed and suspended; next step returns suspended.
    fail_rb_client = InMemoryCartridgeAdminClient(
        responses=[
            _ack_match_lora,
            RuntimeError("rollback timeout"),
        ]
    )
    susp_steward = LiveRecipeSteward(
        base_recipe=base,
        proxy_admin_url="http://127.0.0.1:8082",
        route_name="coder",
        report_dir=tmp_path / "reports_susp",
        current_cartridge_path=v1_dir,
        compile_fn=_compile_stub,
        admin_client=fail_rb_client,
        smoke_fn=lambda _rt: False,
        canary_fn=lambda _b, _c, _p: CanaryResult(baseline_score=0.5, candidate_score=0.8, guardrails_passed=True),
    )
    d_rf = susp_steward.step({"metrics": ["truncation_rate"]})
    assert d_rf.decision == "rollback_failed"
    assert d_rf.rollback_ok is False
    assert susp_steward.suspended is True
    rf_payload = json.loads(d_rf.report_path.read_text(encoding="utf-8"))
    assert rf_payload["suspended"] is True
    assert rf_payload["rollback_ok"] is False

    d_susp = susp_steward.step({"metrics": ["score_delta"]})
    assert d_susp.decision == "suspended"
    assert len(fail_rb_client.calls) == 2
    susp_payload = json.loads(d_susp.report_path.read_text(encoding="utf-8"))
    assert "candidate_path" not in susp_payload


def test_live_steward_validates_non_validating_custom_admin_client(tmp_path: Path) -> None:
    base = _make_sample_recipe()
    v1_dir = _make_dummy_cartridge(tmp_path / "v1", marker="v1")

    def _compile_stub(recipe: RecipeSpec, out_dir: Path) -> Path:
        return _make_dummy_cartridge(out_dir, marker=f"w={recipe.donors[0].weight}")

    class _UnvalidatedAdminClient:
        def __init__(self, responses: list[dict[str, Any]]) -> None:
            self._responses = list(responses)
            self.calls = 0

        def swap(
            self,
            _route: str,
            *,
            path: Path | str | None = None,
            uri: str | None = None,
            recipe: Path | str | None = None,
            expected_lora_name: str | None = None,
            allow_unchanged: bool = False,
            require_lora_name: bool = True,
        ) -> dict[str, Any]:
            self.calls += 1
            return self._responses.pop(0)

    # 1) Mismatched new_lora on promotion + {"swapped": False} on rollback -> rollback_failed & suspended, version unchanged.
    bad_client = _UnvalidatedAdminClient(
        [
            {"swapped": True, "route": "coder", "new_lora": "coder-mismatched"},
            {"swapped": False},
        ]
    )
    steward = LiveRecipeSteward(
        base_recipe=base,
        proxy_admin_url="http://127.0.0.1:8082",
        route_name="coder",
        report_dir=tmp_path / "reports_bad_promo",
        current_cartridge_path=v1_dir,
        compile_fn=_compile_stub,
        admin_client=bad_client,
        canary_fn=lambda _b, _c, _p: CanaryResult(baseline_score=0.5, candidate_score=0.8, guardrails_passed=True),
    )
    dec = steward.step({"metrics": ["score_delta"]})
    assert dec.decision == "rollback_failed"
    assert dec.reason == "swap_failed"
    assert dec.rollback_ok is False
    assert steward.suspended is True
    assert steward.version == 1
    assert bad_client.calls == 2

    # 2) Valid promotion followed by smoke failure + {"swapped": False} rollback -> rollback_failed & suspended, version unchanged.
    def _compile_and_ack(recipe: RecipeSpec, out_dir: Path) -> Path:
        return _make_dummy_cartridge(out_dir, marker=f"smoke-w={recipe.donors[0].weight}")

    class _PromoThenFalseRollback:
        def __init__(self) -> None:
            self.calls = 0

        def swap(
            self,
            route: str,
            *,
            path: Path | str | None = None,
            uri: str | None = None,
            recipe: Path | str | None = None,
            expected_lora_name: str | None = None,
            allow_unchanged: bool = False,
            require_lora_name: bool = True,
        ) -> dict[str, Any]:
            self.calls += 1
            if self.calls == 1:
                assert path is not None
                return {"swapped": True, "route": route, "new_lora": _expected_lora(route, Path(path))}
            return {"swapped": False}

    smoke_bad_client = _PromoThenFalseRollback()
    steward_smoke = LiveRecipeSteward(
        base_recipe=base,
        proxy_admin_url="http://127.0.0.1:8082",
        route_name="coder",
        report_dir=tmp_path / "reports_bad_rb",
        current_cartridge_path=v1_dir,
        compile_fn=_compile_and_ack,
        admin_client=smoke_bad_client,
        smoke_fn=lambda _rt: False,
        canary_fn=lambda _b, _c, _p: CanaryResult(baseline_score=0.5, candidate_score=0.8, guardrails_passed=True),
    )
    dec_smoke = steward_smoke.step({"metrics": ["truncation_rate"]})
    assert dec_smoke.decision == "rollback_failed"
    assert dec_smoke.reason == "post_swap_smoke_failed"
    assert dec_smoke.rollback_ok is False
    assert steward_smoke.suspended is True
    assert steward_smoke.version == 1
    assert smoke_bad_client.calls == 2
