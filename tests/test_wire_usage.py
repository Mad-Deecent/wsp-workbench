"""Unit tests for the shared stdlib-only OpenAI wire usage & finish_reason parser."""

from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

import pytest

from wsp_workbench import wire_usage
from wsp_workbench.wire_usage import (
    ResponseUsageTracker,
    estimate_completion_tokens_json,
    estimate_completion_tokens_sse,
    estimate_prompt_tokens,
    extract_finish_reason,
    extract_finish_reason_json,
    extract_finish_reason_sse,
    extract_finish_reasons,
    extract_sse_delta_chars,
    extract_usage,
    extract_usage_json,
    extract_usage_sse,
    is_non_neg_int,
    is_sse_done,
    join_v1_path,
    parse_json_payload,
    parse_sse_payload,
)


def test_wire_usage_is_stdlib_only() -> None:
    """`wire_usage.py` must import only Python standard library modules."""
    src_path = Path(wire_usage.__file__)
    tree = ast.parse(src_path.read_text(encoding="utf-8"), filename=str(src_path))
    imports: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imports.add(alias.name.split(".", 1)[0])
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            imports.add(node.module.split(".", 1)[0])
    assert imports <= sys.stdlib_module_names


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (0, True),
        (1, True),
        (42, True),
        (-1, False),
        (True, False),
        (False, False),
        (0.0, False),
        (1.0, False),
        (1.5, False),
        ("1", False),
        (None, False),
    ],
)
def test_is_non_neg_int_strict(value: object, expected: bool) -> None:
    assert is_non_neg_int(value) is expected


@pytest.mark.parametrize(
    ("base", "path", "expected"),
    [
        ("http://127.0.0.1:8000/v1", "/v1/chat/completions", "http://127.0.0.1:8000/v1/chat/completions"),
        ("http://127.0.0.1:8000/v1/", "/v1/chat/completions", "http://127.0.0.1:8000/v1/chat/completions"),
        ("http://127.0.0.1:8000/v1", "/chat/completions", "http://127.0.0.1:8000/v1/chat/completions"),
        ("http://127.0.0.1:8000", "/v1/chat/completions", "http://127.0.0.1:8000/v1/chat/completions"),
        ("/api/v1", "/v1/completions", "/api/v1/completions"),
        ("", "/v1/models", "/v1/models"),
    ],
)
def test_join_v1_path(base: str, path: str, expected: str) -> None:
    assert join_v1_path(base, path) == expected


@pytest.mark.parametrize(
    ("usage_obj", "expected"),
    [
        (
            {"prompt_tokens": 12, "completion_tokens": 8, "total_tokens": 20},
            {"prompt_tokens": 12, "completion_tokens": 8, "total_tokens": 20},
        ),
        (
            {"prompt_tokens": 12, "completion_tokens": 8},
            {"prompt_tokens": 12, "completion_tokens": 8, "total_tokens": 20},
        ),
        (
            {"prompt_tokens": 12, "completion_tokens": 8, "total_tokens": None},
            {"prompt_tokens": 12, "completion_tokens": 8, "total_tokens": 20},
        ),
        (
            {"input_tokens": 7, "output_tokens": 3, "total_tokens": 10},
            {"prompt_tokens": 7, "completion_tokens": 3, "total_tokens": 10},
        ),
        (
            {"input_tokens": 7, "output_tokens": 3},
            {"prompt_tokens": 7, "completion_tokens": 3, "total_tokens": 10},
        ),
        (
            {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
            {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
        ),
        # Prefer prompt_tokens/completion_tokens when both pairs are present.
        (
            {"prompt_tokens": 5, "completion_tokens": 6, "input_tokens": 99, "output_tokens": 99},
            {"prompt_tokens": 5, "completion_tokens": 6, "total_tokens": 11},
        ),
    ],
)
def test_extract_usage_valid_and_reconciled(
    usage_obj: dict[str, object], expected: dict[str, int]
) -> None:
    assert extract_usage(usage_obj) == expected


@pytest.mark.parametrize(
    "bad_usage",
    [
        None,
        [],
        "10",
        {},
        {"prompt_tokens": 10},
        {"completion_tokens": 5},
        {"input_tokens": 10},
        {"output_tokens": 5},
        {"prompt_tokens": 10, "output_tokens": 5},
        {"input_tokens": 10, "completion_tokens": 5},
        {"prompt_tokens": True, "completion_tokens": 5},
        {"prompt_tokens": 5, "completion_tokens": False},
        {"prompt_tokens": 5, "completion_tokens": 5, "total_tokens": True},
        {"prompt_tokens": 5.0, "completion_tokens": 5},
        {"prompt_tokens": 5, "completion_tokens": 5.5},
        {"prompt_tokens": 5, "completion_tokens": 5, "total_tokens": 10.0},
        {"input_tokens": 5.0, "output_tokens": 5},
        {"prompt_tokens": -1, "completion_tokens": 5},
        {"prompt_tokens": 5, "completion_tokens": -2},
        {"prompt_tokens": 5, "completion_tokens": 5, "total_tokens": -10},
        {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 99},
        {"input_tokens": 10, "output_tokens": 5, "total_tokens": 99},
        {"prompt_tokens": "10", "completion_tokens": 5},
        {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": "15"},
        {"prompt_tokens": None, "completion_tokens": 5, "input_tokens": 10, "output_tokens": 5},
    ],
)
def test_extract_usage_rejects_invalid(bad_usage: object) -> None:
    assert extract_usage(bad_usage) is None


@pytest.mark.parametrize(
    ("line", "expected"),
    [
        ("data: [DONE]", True),
        ("data:[DONE]", True),
        ("  data:   [DONE]  \r\n", True),
        (b"data: [DONE]\n\n", True),
        (b"data:[DONE]\n", True),
        ("data: {\"choices\":[]}", False),
        ("event: done", False),
        (": keep-alive", False),
        ("", False),
        (b"\xff\xfe", False),
    ],
)
def test_is_sse_done(line: str | bytes, expected: bool) -> None:
    assert is_sse_done(line) is expected


def test_json_and_sse_payload_helpers() -> None:
    assert parse_json_payload(b'{"a": 1}') == {"a": 1}
    assert parse_json_payload("[1, 2]") is None
    assert parse_json_payload(b"{bad") is None
    assert parse_json_payload(b"\xff\xfe") is None

    assert parse_sse_payload('data: {"a": 1}') == {"a": 1}
    assert parse_sse_payload('data:{"a": 1}') == {"a": 1}
    assert parse_sse_payload(b'data: {"a": 1}\n') == {"a": 1}
    assert parse_sse_payload("data: [DONE]") is None
    assert parse_sse_payload("data:[DONE]") is None
    assert parse_sse_payload("data: {bad") is None
    assert parse_sse_payload("data: [1, 2]") is None
    assert parse_sse_payload("event: message") is None
    assert parse_sse_payload(b"\xff\xfe") is None

    body = json.dumps(
        {
            "choices": [
                {"finish_reason": None},
                {"finish_reason": "tool_calls"},
                {"finish_reason": "stop"},
                {"finish_reason": "tool_calls"},
                {"finish_reason": ""},
                {"finish_reason": 123},
            ],
            "usage": {"prompt_tokens": 11, "completion_tokens": 4, "total_tokens": 15},
        }
    ).encode("utf-8")
    assert extract_usage_json(body) == {
        "prompt_tokens": 11,
        "completion_tokens": 4,
        "total_tokens": 15,
    }
    assert extract_finish_reason_json(body) == "tool_calls"

    sse_line = f'data:{body.decode("utf-8")}'
    assert extract_usage_sse(sse_line) == {
        "prompt_tokens": 11,
        "completion_tokens": 4,
        "total_tokens": 15,
    }
    assert extract_finish_reason_sse(sse_line) == "tool_calls"
    assert extract_finish_reasons(json.loads(body)) == ["tool_calls", "stop"]
    assert extract_finish_reason({"choices": []}) == ""
    assert extract_finish_reasons("not-a-dict") == []


def test_estimation_helpers() -> None:
    assert estimate_prompt_tokens({"messages": [{"role": "user", "content": "a" * 30}]}, None) > 1
    assert estimate_prompt_tokens({"prompt": "p" * 30}, None) == 10
    assert estimate_prompt_tokens(None, b"x" * 15) == 5
    assert estimate_prompt_tokens(None, b"") == 1

    sse_content = 'data: {"choices":[{"delta":{"content":"abcdef"}}]}'
    assert extract_sse_delta_chars(sse_content) == 6
    sse_reasoning = 'data:{"choices":[{"delta":{"reasoning_content":"123456789"}}]}'
    assert extract_sse_delta_chars(sse_reasoning) == 9
    sse_tool = 'data: {"choices":[{"delta":{"tool_calls":[{"id":"1","fn":"x"}]}}]}'
    assert extract_sse_delta_chars(sse_tool) > 0
    sse_text = 'data: {"choices":[{"text":"hello"}]}'
    assert extract_sse_delta_chars(sse_text) == 5
    assert extract_sse_delta_chars("data: [DONE]") == 0

    json_body = json.dumps(
        {
            "choices": [
                {
                    "message": {
                        "content": "a" * 45,
                        "reasoning_content": "b" * 45,
                    }
                }
            ]
        }
    ).encode("utf-8")
    assert estimate_completion_tokens_json(json_body) == 30
    assert estimate_completion_tokens_json(b"not-json-1234567") == 4
    assert estimate_completion_tokens_json(json.dumps({"choices": []})) >= 1

    assert estimate_completion_tokens_sse(30, 120) == 10
    assert estimate_completion_tokens_sse(0, 60) == 10
    assert estimate_completion_tokens_sse(0, 0) == 1


def test_response_usage_tracker_json_and_sse_parity() -> None:
    tracker = ResponseUsageTracker(track_estimates=True)
    assert tracker.ingest_sse_line('data: {"choices":[{"delta":{"content":"abc"}}]}') is False
    assert tracker.ingest_sse_line(
        'data:{"choices":[{"delta":{"content":"def"},"finish_reason":"length"}],'
        '"usage":{"prompt_tokens":10.0,"completion_tokens":5,"total_tokens":15}}'
    ) is False
    # Invalid float usage must be ignored completely.
    assert tracker.usage is None
    assert tracker.input_tokens is None
    assert tracker.output_tokens is None
    assert tracker.total_tokens is None
    assert tracker.finish_reasons == ["length"]
    assert tracker.finish_reason == "length"
    assert tracker.last_finish_reason == "length"
    assert tracker.completion_chars == 6
    assert tracker.raw_sse_bytes > 0
    assert tracker.to_gen_ai_attrs() == {"gen_ai.response.finish_reasons": ["length"]}

    # Valid usage accepted; [DONE] returns True with and without space.
    assert tracker.ingest_sse_line(
        b'data: {"choices":[{"finish_reason":"stop"}],'
        b'"usage":{"prompt_tokens":10,"completion_tokens":5,"total_tokens":15}}\n'
    ) is False
    assert tracker.ingest_sse_line("data:[DONE]") is True
    assert tracker.done_seen is True
    assert tracker.usage == {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}
    assert tracker.input_tokens == 10
    assert tracker.output_tokens == 5
    assert tracker.total_tokens == 15
    assert tracker.finish_reasons == ["length", "stop"]
    assert tracker.finish_reason == "length"
    assert tracker.last_finish_reason == "stop"
    assert tracker.to_gen_ai_attrs() == {
        "gen_ai.usage.input_tokens": 10,
        "gen_ai.usage.output_tokens": 5,
        "gen_ai.response.finish_reasons": ["length", "stop"],
    }

    # Re-observing an earlier finish_reason updates last_finish_reason without duplicating finish_reasons.
    assert tracker.ingest_sse_line('data: {"choices":[{"finish_reason":"length"}]}') is False
    assert tracker.finish_reasons == ["length", "stop"]
    assert tracker.last_finish_reason == "length"

    # Empty/null finish_reason chunks leave last_finish_reason intact.
    assert tracker.ingest_sse_line('data: {"choices":[{"finish_reason":null}]}') is False
    assert tracker.last_finish_reason == "length"

    # Verify stop -> length order also preserves last_finish_reason == "length".
    stop_then_length = ResponseUsageTracker()
    assert stop_then_length.ingest_sse_line('data: {"choices":[{"finish_reason":"stop"}]}') is False
    assert stop_then_length.ingest_sse_line('data: {"choices":[{"finish_reason":"length"}]}') is False
    assert stop_then_length.ingest_sse_line("data: [DONE]") is True
    assert stop_then_length.finish_reasons == ["stop", "length"]
    assert stop_then_length.last_finish_reason == "length"

    # JSON ingestion rejects mismatched total_tokens while recording valid finish_reason.
    json_tracker = ResponseUsageTracker()
    json_tracker.ingest_json(
        json.dumps(
            {
                "choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 4, "completion_tokens": 3, "total_tokens": 99},
            }
        ).encode("utf-8")
    )
    assert json_tracker.usage is None
    assert json_tracker.to_gen_ai_attrs() == {"gen_ai.response.finish_reasons": ["stop"]}

    # Valid input_tokens/output_tokens pair is normalized identically for both proxies.
    alt_tracker = ResponseUsageTracker()
    alt_tracker.ingest_json(
        json.dumps({"usage": {"input_tokens": 6, "output_tokens": 2}}).encode("utf-8")
    )
    assert alt_tracker.usage == {"prompt_tokens": 6, "completion_tokens": 2, "total_tokens": 8}
    assert alt_tracker.to_gen_ai_attrs() == {
        "gen_ai.usage.input_tokens": 6,
        "gen_ai.usage.output_tokens": 2,
    }
