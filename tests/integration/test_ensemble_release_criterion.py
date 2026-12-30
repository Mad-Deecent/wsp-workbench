"""Release-criterion integration tests: preflight, external survival, CLI & experiments parity."""

from __future__ import annotations

import json
import subprocess
import sys
import threading
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest
import yaml

from wsp_workbench.cli import main as wsp_main
from wsp_workbench.evolution.legion import compile_ensemble_to_legion_spec
from wsp_workbench.evolution.runner import (
    GeneratorSpec,
    RunSpec,
    SandboxSpec,
    run_baseline_preflight,
    run_evolve,
)
from wsp_workbench.serving.ensemble import (
    EnsembleRoleSpec,
    EnsembleSpec,
    load_ensemble,
    save_ensemble,
)
from wsp_workbench.serving.proxy import (
    BackendConfig,
    CartridgeProxyServer,
    CartridgeResolver,
)
from wsp_workbench.weights.schema import BaseModelSpec


def _start_mock_backend() -> tuple[
    ThreadingHTTPServer, list[dict[str, Any]], list[dict[str, Any]], threading.Thread
]:
    seen: list[dict[str, Any]] = []
    loaded: list[dict[str, Any]] = []
    lock = threading.Lock()

    class _Handler(BaseHTTPRequestHandler):
        def _json(self, code: int, body: dict[str, Any]) -> None:
            raw = json.dumps(body).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path.startswith("/v1/models"):
                self._json(200, {"object": "list", "data": [{"id": "base-m", "object": "model"}]})
                return
            self._json(404, {"error": "not found"})

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            body = json.loads(raw.decode("utf-8")) if raw else {}
            if self.path.startswith("/v1/load_lora_adapter"):
                with lock:
                    loaded.append(dict(body))
                self._json(200, {"status": "loaded", "lora_name": body.get("lora_name")})
                return
            if self.path.startswith("/v1/unload_lora_adapter"):
                self._json(200, {"status": "unloaded"})
                return
            if self.path.startswith("/v1/chat/completions"):
                with lock:
                    seen.append(
                        {
                            "model": body.get("model"),
                            "role": self.headers.get("X-WSP-Role"),
                            "traceparent": self.headers.get("traceparent"),
                        }
                    )
                self._json(
                    200,
                    {
                        "id": "chatcmpl-rc",
                        "object": "chat.completion",
                        "model": body.get("model"),
                        "choices": [
                            {
                                "index": 0,
                                "message": {
                                    "role": "assistant",
                                    "content": "```python\ndef solve():\n    return 2\n```\n",
                                },
                                "finish_reason": "stop",
                            }
                        ],
                        "usage": {"prompt_tokens": 12, "completion_tokens": 8, "total_tokens": 20},
                    },
                )
                return
            self._json(404, {"error": "unknown"})

        def log_message(self, format: str, *args: object) -> None:
            return None

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return srv, seen, loaded, t


def _make_ensemble(path: Path) -> EnsembleSpec:
    ens = EnsembleSpec(
        name="release-squad",
        description="Shared release-criterion squad.",
        base_model=BaseModelSpec(model_id="base-m", arch="qwen3", num_layers=36, revision="rev-1"),
        roles={
            "orch": EnsembleRoleSpec(
                adapter_id="hf://org/orch-r16",
                summary="Orchestrator",
                use_for=["planning"],
                avoid_for=["bulk coding"],
                delegates_to=["coding"],
                budget_share=0.3,
            ),
            "coding": EnsembleRoleSpec(
                adapter_id="hf://org/coding-r16",
                summary="Coder",
                use_for=["coding"],
                avoid_for=["gating"],
                fallback_to="orch",
                budget_share=0.7,
            ),
        },
    )
    save_ensemble(ens, path)
    return ens


def _init_git_repo(repo_dir: Path) -> None:
    repo_dir.mkdir(parents=True, exist_ok=True)
    (repo_dir / "README.md").write_text("test\n", encoding="utf-8")
    subprocess.run(["git", "init", "-q"], cwd=repo_dir, check=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=repo_dir, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=repo_dir, check=True)
    subprocess.run(["git", "add", "."], cwd=repo_dir, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=repo_dir, check=True)


def test_baseline_preflight_accepts_low_score_and_rejects_broken_evals(tmp_path: Path) -> None:
    prog = tmp_path / "sol.py"
    prog.write_text("def solve(): return 1\n", encoding="utf-8")

    # Legitimate low finite score passes.
    ev_low = tmp_path / "ev_low.py"
    ev_low.write_text("def evaluate(p):\n    return {'combined_score': -5.0}\n", encoding="utf-8")
    pf = run_baseline_preflight(ev_low, prog)
    assert pf["passed"] is True
    assert pf["score"] == -5.0

    # Crash / eval_failed fails fast.
    ev_crash = tmp_path / "ev_crash.py"
    ev_crash.write_text("def evaluate(p):\n    raise RuntimeError('boom')\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="preflight"):
        run_baseline_preflight(ev_crash, prog)

    # Missing combined_score fails fast.
    ev_missing = tmp_path / "ev_missing.py"
    ev_missing.write_text("def evaluate(p):\n    return {'other': 1.0}\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="combined_score"):
        run_baseline_preflight(ev_missing, prog)

    # NaN / Inf fails fast (subprocess local runner reports eval_failed=true; direct dict hits non-finite).
    ev_nan = tmp_path / "ev_nan.py"
    ev_nan.write_text(
        "def evaluate(p):\n    return {'combined_score': float('nan')}\n", encoding="utf-8"
    )
    with pytest.raises(RuntimeError, match="eval_failed=true|non-finite"):
        run_baseline_preflight(ev_nan, prog)
    with pytest.raises(RuntimeError, match="non-finite"):
        run_baseline_preflight(lambda _p: {"combined_score": float("nan")}, prog)
    with pytest.raises(RuntimeError, match="non-finite"):
        run_baseline_preflight(lambda _p: {"combined_score": float("inf")}, prog)

    # Malformed non-dict result fails fast (subprocess raises ValueError; direct callable hits malformed).
    ev_bad = tmp_path / "ev_bad.py"
    ev_bad.write_text("def evaluate(p):\n    return 'not-a-dict'\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="preflight failed|malformed"):
        run_baseline_preflight(ev_bad, prog)
    with pytest.raises(RuntimeError, match="malformed"):
        run_baseline_preflight(lambda _p: "not-a-dict", prog)


def test_release_criterion_cli_experiments_and_legion_share_resolved_ensemble(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    backend, seen, loaded, t_back = _start_mock_backend()
    b_url = f"http://127.0.0.1:{backend.server_address[1]}/v1"
    try:
        ens_path = tmp_path / "ensemble.yaml"
        ens = _make_ensemble(ens_path)

        prog = tmp_path / "initial_program.py"
        prog.write_text("def solve():\n    return 1\n", encoding="utf-8")
        ev = tmp_path / "evaluator.py"
        ev.write_text(
            "import importlib.util\n"
            "def evaluate(p):\n"
            "    spec = importlib.util.spec_from_file_location('cand', p)\n"
            "    mod = importlib.util.module_from_spec(spec)\n"
            "    spec.loader.exec_module(mod)\n"
            "    val = mod.solve()\n"
            "    return {'combined_score': float(val)}\n",
            encoding="utf-8",
        )
        cfg = tmp_path / "config.yaml"
        cfg.write_text(
            yaml.safe_dump(
                {
                    "max_iterations": 1,
                    "diff_based_evolution": False,
                    "llm": {
                        "api_base": b_url,
                        "models": [],
                        "temperature": 0.0,
                        "max_tokens": 128,
                    },
                    "evaluator": {"timeout": 30, "parallel_evaluations": 1},
                }
            ),
            encoding="utf-8",
        )

        # 1. Ordinary `wsp evolve` CLI path with --ensemble --manage-proxy --synthesizer-role orch
        cli_out = tmp_path / "cli_out"
        rc = wsp_main(
            [
                "evolve",
                str(prog),
                str(ev),
                "-c",
                str(cfg),
                "--mode",
                "vllm",
                "--base-url",
                b_url,
                "--ensemble",
                str(ens_path),
                "--manage-proxy",
                "--proxy-remote-hf-passthrough",
                "--synthesizer-role",
                "orch",
                "--iterations",
                "1",
                "--out-dir",
                str(cli_out),
            ]
        )
        assert rc == 0
        cli_summary = json.loads((cli_out / "run_summary.json").read_text(encoding="utf-8"))
        assert cli_summary["ensemble_sha256"] == ens.canonical_sha256()
        assert cli_summary["managed_proxy"] is True
        assert cli_summary["synthesizer_role"] == "orch"
        assert cli_summary["baseline_preflight"]["passed"] is True
        assert cli_summary["baseline_preflight"]["score"] == 1.0
        assert cli_summary["token_accounting"]["proxy_complete"] is True
        assert cli_summary["proxy_stats"]["total_tokens"] > 0

        # 2. Developer benchmark driver (`experiments/run_ensemble_eval.py`) reusing run_evolve
        exp_dir = str(Path(__file__).resolve().parents[2] / "experiments")
        if exp_dir not in sys.path:
            sys.path.insert(0, exp_dir)
        import run_ensemble_eval as ree

        repo_dir = tmp_path / "repo"
        _init_git_repo(repo_dir)
        exp_out = tmp_path / "exp_out"
        exp_res = ree.run_ensemble_eval(
            ensemble_path=ens_path,
            initial_program=prog,
            evaluator=ev,
            out_dir=exp_out,
            model_revision="rev-1",
            image_digest="sha256:local-test",
            seed=42,
            mode="vllm",
            base_url=b_url,
            config_path=cfg,
            iterations=1,
            synthesizer_role="orch",
            manage_proxy=True,
            proxy_remote_hf_passthrough=True,
            repo_dir=repo_dir,
        )
        exp_summary = exp_res["run_summary"]
        assert exp_summary["ensemble_sha256"] == cli_summary["ensemble_sha256"]
        assert exp_summary["role_models"] == cli_summary["role_models"]
        assert exp_summary["synthesizer_role"] == cli_summary["synthesizer_role"]
        assert exp_summary["baseline_preflight"]["score"] == cli_summary["baseline_preflight"]["score"]
        assert exp_summary["best_score"] == cli_summary["best_score"]
        assert exp_res["manifest"]["seed"] == 42

        # 3. Unknown synthesizer_role fails closed before spending compute.
        with pytest.raises(ValueError, match="not declared in ensemble"):
            run_evolve(
                RunSpec(
                    initial_program=prog,
                    evaluator=ev,
                    config_path=cfg,
                    out_dir=tmp_path / "bad_synth",
                    generator=GeneratorSpec(
                        mode="vllm",
                        ensemble_path=ens_path,
                        synthesizer_role="nonexistent",
                    ),
                )
            )

        # 4. External proxy survives run_evolve(manage_proxy=False) untouched.
        ext_cfg = ens.compile_proxy_config(
            backends=[BackendConfig(url=b_url, remote_hf_passthrough=True)],
            served_base_model="base-m",
        )
        with CartridgeProxyServer(
            ext_cfg,
            CartridgeResolver(tmp_path / "ext_cache"),
            host="127.0.0.1",
            port=0,
            admin_host="127.0.0.1",
            admin_port=0,
            reconcile_on_start=False,
        ) as ext_srv:
            # Verify Legion compiles identically to the same shared proxy routes (peer-only).
            legion_spec = yaml.safe_load(
                compile_ensemble_to_legion_spec(
                    load_ensemble(ens_path),
                    task="shared routing check",
                    proxy_url=ext_srv.url,
                    tier="quick",
                )
            )
            assert legion_spec["agents"]["roles"]["orch"]["model"] == "role/orch"
            assert legion_spec["agents"]["roles"]["coding"]["model"] == "role/coding"
            assert "synthesizer" not in json.dumps(legion_spec)

            run_evolve(
                RunSpec(
                    initial_program=prog,
                    evaluator=ev,
                    config_path=cfg,
                    out_dir=tmp_path / "ext_run",
                    sandbox=SandboxSpec(backend="local"),
                    generator=GeneratorSpec(
                        mode="vllm",
                        base_url=ext_srv.url,
                        ensemble_path=ens_path,
                        manage_proxy=False,
                    ),
                )
            )
            # External proxy MUST still be alive and serving after run_evolve exits.
            with urllib.request.urlopen(f"{ext_srv.url}/models", timeout=3.0) as resp:
                assert resp.status == 200
                ids = {d["id"] for d in json.loads(resp.read().decode("utf-8"))["data"]}
                assert {"role/orch", "role/coding"}.issubset(ids)
            # Also send a coding-role request directly to ext_srv to verify both roles rewrite to LoRA names.
            req_coding = urllib.request.Request(
                f"{ext_srv.url}/chat/completions",
                data=json.dumps(
                    {"model": "role/coding", "messages": [{"role": "user", "content": "hi"}]}
                ).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req_coding, timeout=5.0) as resp:
                assert resp.status == 200
            loaded_paths = {item.get("lora_path") for item in loaded}
            loaded_names = {item.get("lora_name") for item in loaded}
            assert "org/orch-r16" in loaded_paths
            assert "org/coding-r16" in loaded_paths
            assert any(r["model"] in loaded_names for r in seen)

        # 5. Parity fixture helper passes when valid agrees and invalid agrees to fail.
        invalid_prog = tmp_path / "invalid_program.py"
        invalid_prog.write_text("def broken(:\n", encoding="utf-8")

        def _fake_check_parity(program_path: Path, evaluator_path: Path, **kw: Any) -> dict[str, Any]:
            del evaluator_path, kw
            if "invalid" in program_path.name:
                return {
                    "local_score": -1e9,
                    "remote_score": -1e9,
                    "local_failed": True,
                    "remote_failed": True,
                    "delta": 0.0,
                    "passed": False,
                }
            return {
                "local_score": 1.0,
                "remote_score": 1.0,
                "local_failed": False,
                "remote_failed": False,
                "delta": 0.0,
                "passed": True,
            }

        monkeypatch.setattr(
            "wsp_workbench.evolution.evaluators.sandboxed.check_evaluator_parity",
            _fake_check_parity,
        )
        parity = ree.verify_parity_fixtures(
            evaluator_path=ev, valid_program=prog, invalid_program=invalid_prog, backend="docker"
        )
        assert parity["passed"] is True
        assert parity["invalid"]["agreement_ok"] is True
    finally:
        backend.shutdown()
        backend.server_close()
        t_back.join(timeout=5)


@pytest.mark.asyncio
async def test_custom_and_single_role_ensembles_dispatch_cleanly(tmp_path: Path) -> None:
    from wsp_workbench.evolution.runner import build_openevolve_config
    from wsp_workbench.runtime.sandboxes import SandboxExecResult

    prog = tmp_path / "sol.py"
    prog.write_text("def f():\n    return 1\n", encoding="utf-8")
    ev = tmp_path / "ev.py"
    ev.write_text("def evaluate(p):\n    return {'combined_score': 1.0}\n", encoding="utf-8")

    # 1. Custom non-hardcoded role `criticx` + 2. Single-role `solver` ensemble
    for ens_name, roles in (
        (
            "custom-criticx",
            {
                "planner": EnsembleRoleSpec(
                    adapter_id="hf://org/plan",
                    summary="Plan moves.",
                    use_for=["planning"],
                    avoid_for=["edits"],
                    budget_share=0.5,
                ),
                "criticx": EnsembleRoleSpec(
                    adapter_id="hf://org/crit",
                    summary="Custom adversarial reviewer.",
                    use_for=["edge-case auditing"],
                    avoid_for=["rewriting files"],
                    budget_share=0.5,
                ),
            },
        ),
        (
            "single-solver",
            {
                "solver": EnsembleRoleSpec(
                    adapter_id="hf://org/solve",
                    summary="Single specialist.",
                    use_for=["solving"],
                    avoid_for=["nothing"],
                    budget_share=1.0,
                ),
            },
        ),
    ):
        ens_path = tmp_path / f"{ens_name}.yaml"
        save_ensemble(
            EnsembleSpec(
                name=ens_name,
                base_model=BaseModelSpec(model_id="base-m", arch="qwen3", num_layers=36),
                roles=roles,
            ),
            ens_path,
        )
        oe_cfg = build_openevolve_config(
            RunSpec(
                initial_program=prog,
                evaluator=ev,
                generator=GeneratorSpec(
                    mode="swarm",
                    base_url="http://127.0.0.1:8000/v1",
                    ensemble_path=ens_path,
                    select_best=False,
                ),
            )
        )
        m_cfg = oe_cfg.llm.models[0]
        swarm = m_cfg.init_client(m_cfg)  # type: ignore[misc]
        assert [r for r, _ in swarm._roster] == sorted(roles.keys())

        seen_sids: list[str] = []

        class _FakeSB:
            workdir = "/workspace"
            supports_host_loopback = True

            def host_url(self, u: str) -> str:
                return u

            async def start(self) -> None:
                return None

            async def stop(self) -> None:
                return None

            async def exec(self, command: str, **kw: Any) -> SandboxExecResult:
                del kw
                if "cat " in command:
                    return SandboxExecResult(0, "def f():\n    return 2\n", "")
                return SandboxExecResult(0, "", "")

        class _FakeSynth:
            last_usage = {"prompt_tokens": 5, "completion_tokens": 5, "total_tokens": 10}

            async def generate_with_context(self, **kw: Any) -> str:
                del kw
                return "```python\ndef f():\n    return 2\n```"

        def _mk_sb(sid: str) -> _FakeSB:
            seen_sids.append(sid)
            return _FakeSB()

        swarm.sandbox_factory = _mk_sb
        swarm._synthesizer = _FakeSynth()
        await swarm.generate("improve sol.py")
        assert len(seen_sids) == len(roles)
        for rname in roles:
            assert any(rname in sid for sid in seen_sids)
