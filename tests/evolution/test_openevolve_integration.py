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
