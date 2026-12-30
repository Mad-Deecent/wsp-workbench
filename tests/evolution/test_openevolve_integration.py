"""End-to-end integration test driving real `run_evolve` against `examples/quickstart/`."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from wsp_workbench.evolution.runner import GeneratorSpec, RunSpec, run_evolve

_IMPROVED = """\
# EVOLVE-BLOCK-START
def search_minimum(func, bounds=(-5.0, 5.0), steps=200):
    best_x, best_y = 0.0, 0.0
    best_val = func(best_x, best_y)
    lo, hi = bounds
    for i in range(25):
        for j in range(25):
            x = lo + (hi - lo) * i / 24.0
            y = lo + (hi - lo) * j / 24.0
            val = func(x, y)
            if val < best_val:
                best_x, best_y, best_val = x, y, val
    return best_x, best_y
# EVOLVE-BLOCK-END
"""


class _StubOpenAIHandler(BaseHTTPRequestHandler):
    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        _ = self.rfile.read(length)
        payload = json.dumps(
            {
                "choices": [{"message": {"content": f"```python\n{_IMPROVED}\n```"}}],
                "usage": {"prompt_tokens": 50, "completion_tokens": 40, "total_tokens": 90},
            }
        ).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, format: str, *args: object) -> None:
        return None


def test_run_evolve_against_quickstart_improves_score(tmp_path: Path) -> None:
    qs = Path(__file__).resolve().parents[2] / "examples" / "quickstart"
    out_dir = tmp_path / "run"

    server = ThreadingHTTPServer(("127.0.0.1", 0), _StubOpenAIHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        summary = run_evolve(
            RunSpec(
                initial_program=qs / "initial_program.py",
                evaluator=qs / "evaluator.py",
                config_path=qs / "config.yaml",
                iterations=2,
                parallel_evaluations=1,
                out_dir=out_dir,
                generator=GeneratorSpec(
                    mode="vllm",
                    model="stub-model",
                    base_url=f"http://127.0.0.1:{port}/v1",
                    api_key="EMPTY",
                ),
            )
        )
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)

    assert (out_dir / "summary.json").exists()
    persisted = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert persisted["mode"] == "vllm"
    assert summary["best_score"] > 1.35
    assert summary["total_tokens"] >= 90


def test_run_evolve_prefers_proxy_stats_over_log_regex(tmp_path: Path) -> None:
    qs = Path(__file__).resolve().parents[2] / "examples" / "quickstart"
    out_dir = tmp_path / "run-proxy"
    logs_dir = out_dir / "logs"
    logs_dir.mkdir(parents=True)
    # Seed a misleading log line; HostLLMProxy's exact counters must win.
    (logs_dir / "openevolve_zzzzzz_stale.log").write_text(
        "INFO - Total LLM Token Usage (99 calls): "
        "total_tokens=999999 (prompt_tokens=888888, completion_tokens=111111)\n",
        encoding="utf-8",
    )

    server = ThreadingHTTPServer(("127.0.0.1", 0), _StubOpenAIHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        summary = run_evolve(
            RunSpec(
                initial_program=qs / "initial_program.py",
                evaluator=qs / "evaluator.py",
                config_path=qs / "config.yaml",
                iterations=2,
                parallel_evaluations=1,
                out_dir=out_dir,
                generator=GeneratorSpec(
                    mode="vllm",
                    model="stub-model",
                    base_url=f"http://127.0.0.1:{port}/v1",
                    api_key="EMPTY",
                    max_token_budget=10000,
                ),
            )
        )
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)

    pstats = summary["proxy_stats"]
    acct = summary["token_accounting"]
    assert pstats["total_tokens"] > 0
    assert pstats["estimated_usage_requests"] == 0
    assert acct["source"] == "proxy"
    assert acct["proxy_complete"] is True
    assert acct["proxy_estimated_usage"] is False
    assert acct["has_separate_evaluator_models"] is False
    assert acct["proxy_tokens"]["total_tokens"] == pstats["total_tokens"]
    assert summary["prompt_tokens"] == pstats["prompt_tokens"]
    assert summary["completion_tokens"] == pstats["completion_tokens"]
    assert summary["total_tokens"] == pstats["total_tokens"]
    assert summary["total_tokens"] != 999999


class _NoUsageStubOpenAIHandler(BaseHTTPRequestHandler):
    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        _ = self.rfile.read(length)
        payload = json.dumps(
            {
                "choices": [{"message": {"content": f"```python\n{_IMPROVED}\n```"}}],
            }
        ).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, format: str, *args: object) -> None:
        return None


def test_run_evolve_proxy_estimated_usage_does_not_overwrite_totals(tmp_path: Path) -> None:
    qs = Path(__file__).resolve().parents[2] / "examples" / "quickstart"
    out_dir = tmp_path / "run-est"
    logs_dir = out_dir / "logs"
    logs_dir.mkdir(parents=True)
    (logs_dir / "openevolve_zzzzzz_ref.log").write_text(
        "INFO - Total LLM Token Usage (2 calls): "
        "total_tokens=1234 (prompt_tokens=1000, completion_tokens=234)\n",
        encoding="utf-8",
    )

    server = ThreadingHTTPServer(("127.0.0.1", 0), _NoUsageStubOpenAIHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        summary = run_evolve(
            RunSpec(
                initial_program=qs / "initial_program.py",
                evaluator=qs / "evaluator.py",
                config_path=qs / "config.yaml",
                iterations=1,
                parallel_evaluations=1,
                out_dir=out_dir,
                generator=GeneratorSpec(
                    mode="vllm",
                    model="stub-model",
                    base_url=f"http://127.0.0.1:{port}/v1",
                    api_key="EMPTY",
                    max_token_budget=100000,
                ),
            )
        )
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)

    pstats = summary["proxy_stats"]
    acct = summary["token_accounting"]
    assert pstats["estimated_usage_requests"] > 0
    assert acct["proxy_estimated_usage"] is True
    assert acct["proxy_complete"] is False
    assert acct["source"] == "openevolve_log_or_checkpoint"
    assert summary["total_tokens"] == acct["openevolve_tokens"]["total_tokens"]
    assert summary["total_tokens"] != pstats["total_tokens"]


def test_run_evolve_separate_evaluator_models_marks_proxy_incomplete(
    tmp_path: Path,
) -> None:
    import yaml

    qs = Path(__file__).resolve().parents[2] / "examples" / "quickstart"
    cfg_data = yaml.safe_load((qs / "config.yaml").read_text(encoding="utf-8"))
    cfg_data.setdefault("llm", {})["evaluator_models"] = [
        {"name": "judge-model", "api_base": "http://127.0.0.1:9/v1", "api_key": "EMPTY"}
    ]
    cfg_path = tmp_path / "config_eval_models.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg_data), encoding="utf-8")

    out_dir = tmp_path / "run-sep-eval"
    logs_dir = out_dir / "logs"
    logs_dir.mkdir(parents=True)
    (logs_dir / "openevolve_zzzzzz_ref.log").write_text(
        "INFO - Total LLM Token Usage (2 calls): "
        "total_tokens=777 (prompt_tokens=600, completion_tokens=177)\n",
        encoding="utf-8",
    )

    server = ThreadingHTTPServer(("127.0.0.1", 0), _StubOpenAIHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        summary = run_evolve(
            RunSpec(
                initial_program=qs / "initial_program.py",
                evaluator=qs / "evaluator.py",
                config_path=cfg_path,
                iterations=1,
                parallel_evaluations=1,
                out_dir=out_dir,
                generator=GeneratorSpec(
                    mode="vllm",
                    model="stub-model",
                    base_url=f"http://127.0.0.1:{port}/v1",
                    api_key="EMPTY",
                    max_token_budget=100000,
                ),
            )
        )
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)

    acct = summary["token_accounting"]
    assert acct["has_separate_evaluator_models"] is True
    assert acct["proxy_estimated_usage"] is False
    assert acct["proxy_complete"] is False
    assert acct["source"] == "openevolve_log_or_checkpoint"
    assert summary["total_tokens"] == acct["openevolve_tokens"]["total_tokens"]
    assert summary["total_tokens"] != acct["proxy_tokens"]["total_tokens"]


def test_run_evolve_partial_usage_marks_proxy_incomplete(tmp_path: Path) -> None:
    class _PartialUsageHandler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length)
            payload = json.dumps(
                {
                    "choices": [{"message": {"content": f"```python\n{_IMPROVED}\n```"}}],
                    "usage": {"prompt_tokens": 100},
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, format: str, *args: object) -> None:
            return None

    qs = Path(__file__).resolve().parents[2] / "examples" / "quickstart"
    out_dir = tmp_path / "run-partial"
    logs_dir = out_dir / "logs"
    logs_dir.mkdir(parents=True)
    (logs_dir / "openevolve_zzzzzz_ref.log").write_text(
        "INFO - Total LLM Token Usage (1 calls): "
        "total_tokens=432 (prompt_tokens=300, completion_tokens=132)\n",
        encoding="utf-8",
    )

    server = ThreadingHTTPServer(("127.0.0.1", 0), _PartialUsageHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        summary = run_evolve(
            RunSpec(
                initial_program=qs / "initial_program.py",
                evaluator=qs / "evaluator.py",
                config_path=qs / "config.yaml",
                iterations=1,
                parallel_evaluations=1,
                out_dir=out_dir,
                generator=GeneratorSpec(
                    mode="vllm",
                    model="stub-model",
                    base_url=f"http://127.0.0.1:{port}/v1",
                    api_key="EMPTY",
                    max_token_budget=100000,
                ),
            )
        )
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)

    pstats = summary["proxy_stats"]
    acct = summary["token_accounting"]
    assert pstats["estimated_usage_requests"] == 1
    assert acct["proxy_estimated_usage"] is True
    assert acct["proxy_complete"] is False
    assert acct["source"] == "openevolve_log_or_checkpoint"


def test_resolve_proxy_timeout_s_respects_floor_and_models() -> None:
    from types import SimpleNamespace

    from wsp_workbench.evolution.runner import _resolve_proxy_timeout_s

    assert _resolve_proxy_timeout_s(SimpleNamespace(timeout=60, models=[])) == 180.0
    assert _resolve_proxy_timeout_s(SimpleNamespace(timeout=360, models=[])) == 360.0
    assert (
        _resolve_proxy_timeout_s(
            SimpleNamespace(
                timeout=360,
                models=[
                    SimpleNamespace(timeout=120),
                    SimpleNamespace(timeout=420),
                    SimpleNamespace(timeout=float("nan")),
                    SimpleNamespace(timeout=float("inf")),
                    SimpleNamespace(timeout=-5),
                    SimpleNamespace(timeout=True),
                ],
            )
        )
        == 420.0
    )


def test_run_evolve_propagates_llm_timeout_to_proxies_and_client_factory(
    tmp_path: Path, monkeypatch: object
) -> None:
    import yaml

    import wsp_workbench.evolution.runner as runner_mod
    from wsp_workbench.evolution.runner import build_openevolve_config

    qs = Path(__file__).resolve().parents[2] / "examples" / "quickstart"
    cfg = yaml.safe_load((qs / "config.yaml").read_text(encoding="utf-8"))
    cfg["llm"]["timeout"] = 360
    cfg_path = tmp_path / "cfg_360.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    # 1) Client factory fallback timeout matches oe.llm.timeout.
    spec_plain = RunSpec(
        initial_program=qs / "initial_program.py",
        evaluator=qs / "evaluator.py",
        config_path=cfg_path,
        iterations=1,
        parallel_evaluations=1,
        out_dir=tmp_path / "build-only",
        generator=GeneratorSpec(
            mode="vllm",
            model="stub-model",
            base_url="http://127.0.0.1:9999/v1",
            api_key="EMPTY",
        ),
    )
    oe_cfg = build_openevolve_config(spec_plain)
    assert oe_cfg.llm.models[0].init_client.timeout == 360.0  # type: ignore[union-attr]

    # 2) Direct HostLLMProxy path (manage_proxy=False) gets exact 360.0.
    seen_host_timeouts: list[float] = []
    seen_backend_timeouts: list[float] = []
    orig_host = runner_mod.HostLLMProxy

    class _SpyHostProxy:
        def __init__(self, *args: object, **kwargs: object) -> None:
            seen_host_timeouts.append(float(kwargs["timeout_s"]))  # type: ignore[arg-type]
            self._inner = orig_host(*args, **kwargs)  # type: ignore[arg-type]

        def __enter__(self) -> object:
            return self._inner.__enter__()

        def __exit__(self, *exc: object) -> object:
            return self._inner.__exit__(*exc)

    class _FakeManagedProxy:
        def __init__(self, proxy_cfg: object, **kwargs: object) -> None:
            seen_backend_timeouts.extend(
                float(b.timeout_s) for b in proxy_cfg.backends  # type: ignore[attr-defined]
            )
            self.pid = 12345
            self.proxy_url = "http://127.0.0.1:9998/v1"

        def __enter__(self) -> _FakeManagedProxy:
            return self

        def __exit__(self, *exc: object) -> bool:
            return False

    from types import SimpleNamespace

    monkeypatch.setattr(runner_mod, "HostLLMProxy", _SpyHostProxy)  # type: ignore[attr-defined]
    monkeypatch.setattr(runner_mod, "ManagedCartridgeProxy", _FakeManagedProxy)  # type: ignore[attr-defined]
    monkeypatch.setattr(  # type: ignore[attr-defined]
        runner_mod,
        "run_evolution",
        lambda **kwargs: SimpleNamespace(
            best_score=0.0,
            metrics={},
            best_program=None,
        ),
    )

    run_evolve(
        RunSpec(
            initial_program=qs / "initial_program.py",
            evaluator=qs / "evaluator.py",
            config_path=cfg_path,
            iterations=1,
            parallel_evaluations=1,
            out_dir=tmp_path / "run-direct",
            generator=GeneratorSpec(
                mode="vllm",
                model="stub-model",
                base_url="http://127.0.0.1:9999/v1",
                api_key="EMPTY",
                max_token_budget=10000,
                preflight_evaluator=False,
            ),
        )
    )
    assert seen_host_timeouts == [360.0]

    # 3) ManagedCartridgeProxy path (manage_proxy=True) gets backend=360.0, outer HostLLMProxy=365.0.
    ens_path = tmp_path / "ens.yaml"
    ens_path.write_text(
        yaml.safe_dump(
            {
                "schema_version": "wsp-ensemble/v1",
                "name": "timeout-test",
                "description": "Unit test ensemble for timeout propagation.",
                "base_model": {
                    "model_id": "stub/model",
                    "arch_family": "qwen2",
                    "model_type": "qwen3",
                },
                "roles": {
                    "coding": {
                        "adapter_id": "hf://org/repo",
                        "summary": "Coding specialist.",
                        "use_for": ["solving tasks"],
                        "avoid_for": ["breaking interfaces"],
                        "budget_share": 1.0,
                        "adaptation": {"mode": "frozen"},
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    seen_host_timeouts.clear()
    seen_backend_timeouts.clear()
    run_evolve(
        RunSpec(
            initial_program=qs / "initial_program.py",
            evaluator=qs / "evaluator.py",
            config_path=cfg_path,
            iterations=1,
            parallel_evaluations=1,
            out_dir=tmp_path / "run-managed",
            generator=GeneratorSpec(
                mode="vllm",
                ensemble_path=ens_path,
                manage_proxy=True,
                base_url="http://127.0.0.1:9999/v1",
                api_key="EMPTY",
                max_token_budget=10000,
                preflight_evaluator=False,
            ),
        )
    )
    assert seen_backend_timeouts == [360.0]
    assert seen_host_timeouts == [365.0]
