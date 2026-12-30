"""End-to-end integration test driving real `run_evolve` against `examples/quickstart/`."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from evoswarm.evolve_bridge import GeneratorSpec, RunSpec, run_evolve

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
    qs = Path(__file__).resolve().parents[1] / "examples" / "quickstart"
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
    qs = Path(__file__).resolve().parents[1] / "examples" / "quickstart"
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
    assert pstats["total_tokens"] > 0
    assert summary["prompt_tokens"] == pstats["prompt_tokens"]
    assert summary["completion_tokens"] == pstats["completion_tokens"]
    assert summary["total_tokens"] == pstats["total_tokens"]
    assert summary["total_tokens"] != 999999
