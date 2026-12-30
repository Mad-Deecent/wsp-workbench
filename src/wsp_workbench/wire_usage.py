"""Stdlib-only OpenAI JSON/SSE wire usage, finish_reason, and `/v1` path helpers.

Shared between ``wsp_workbench.serving.proxy.CartridgeProxyServer`` and
``wsp_workbench.evolution.auth_proxy.HostLLMProxy`` while keeping both proxies
in separate OS processes with distinct trust boundaries (ADR-0002).
"""

from __future__ import annotations

import json
from typing import Any


def is_non_neg_int(value: Any) -> bool:
    """Return True iff ``value`` is a non-negative integer (rejects ``bool`` and ``float``)."""
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def join_v1_path(base: str, path: str) -> str:
    """Join a base URL/prefix and request path without duplicating a ``/v1`` segment."""
    clean_base = base.rstrip("/")
    if clean_base.endswith("/v1") and path.startswith("/v1/"):
        return f"{clean_base}{path[3:]}"
    return f"{clean_base}{path}"


def _extract_sse_data_text(line: str | bytes) -> str | None:
    if isinstance(line, bytes):
        try:
            text = line.decode("utf-8")
        except UnicodeDecodeError:
            return None
    else:
        text = line
    stripped = text.strip()
    if not stripped.startswith("data:"):
        return None
    return stripped[5:].strip()


def is_sse_done(line: str | bytes) -> bool:
    """Return True iff ``line`` is an SSE termination marker (``data: [DONE]`` / ``data:[DONE]``)."""
    return _extract_sse_data_text(line) == "[DONE]"


def parse_json_payload(data: bytes | str) -> dict[str, Any] | None:
    """Parse a UTF-8 JSON object payload, returning ``None`` on malformed or non-dict input."""
    if not data:
        return None
    try:
        text = data.decode("utf-8") if isinstance(data, bytes) else data
        parsed = json.loads(text)
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None
    return parsed if isinstance(parsed, dict) else None


def parse_sse_payload(line: str | bytes) -> dict[str, Any] | None:
    """Parse an SSE ``data:`` JSON object line, returning ``None`` for non-data, ``[DONE]``, or invalid JSON."""
    payload = _extract_sse_data_text(line)
    if not payload or payload == "[DONE]":
        return None
    try:
        parsed = json.loads(payload)
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


def extract_usage(usage_obj: Any) -> dict[str, int] | None:
    """Validate and normalize an OpenAI ``usage`` object to strict non-negative integers.

    Accepts ``(prompt_tokens, completion_tokens)`` or, when neither key is present,
    ``(input_tokens, output_tokens)``. Rejects booleans, floats, strings, negative values,
    partial pairs, and mismatched ``total_tokens``.
    """
    if not isinstance(usage_obj, dict):
        return None
    if "prompt_tokens" in usage_obj or "completion_tokens" in usage_obj:
        prompt = usage_obj.get("prompt_tokens")
        completion = usage_obj.get("completion_tokens")
    elif "input_tokens" in usage_obj or "output_tokens" in usage_obj:
        prompt = usage_obj.get("input_tokens")
        completion = usage_obj.get("output_tokens")
    else:
        return None

    if not (is_non_neg_int(prompt) and is_non_neg_int(completion)):
        return None
    expected_total = prompt + completion
    total = usage_obj.get("total_tokens")
    if total is not None and (not is_non_neg_int(total) or total != expected_total):
        return None
    return {
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "total_tokens": expected_total,
    }


def extract_usage_json(data: bytes | str) -> dict[str, int] | None:
    """Extract strictly validated token usage from a JSON response body."""
    parsed = parse_json_payload(data)
    if parsed is None:
        return None
    return extract_usage(parsed.get("usage"))


def extract_usage_sse(line: str | bytes) -> dict[str, int] | None:
    """Extract strictly validated token usage from an SSE ``data:`` line."""
    parsed = parse_sse_payload(line)
    if parsed is None:
        return None
    return extract_usage(parsed.get("usage"))


def extract_finish_reasons(payload: Any) -> list[str]:
    """Extract distinct non-empty string ``finish_reason`` values from ``choices`` in order."""
    if not isinstance(payload, dict):
        return []
    choices = payload.get("choices")
    if not isinstance(choices, list):
        return []
    reasons: list[str] = []
    for choice in choices:
        if not isinstance(choice, dict):
            continue
        fr = choice.get("finish_reason")
        if isinstance(fr, str) and fr and fr not in reasons:
            reasons.append(fr)
    return reasons


def extract_finish_reason(payload: Any) -> str:
    """Return the first non-empty string ``finish_reason`` from ``choices``, or ``""``."""
    reasons = extract_finish_reasons(payload)
    return reasons[0] if reasons else ""


def extract_finish_reason_json(data: bytes | str) -> str:
    """Extract the first non-empty string ``finish_reason`` from a JSON response body."""
    return extract_finish_reason(parse_json_payload(data))


def extract_finish_reason_sse(line: str | bytes) -> str:
    """Extract the first non-empty string ``finish_reason`` from an SSE ``data:`` line."""
    return extract_finish_reason(parse_sse_payload(line))


def count_choice_chars(payload: Any, *, field_name: str) -> int:
    """Count output characters across ``choices`` for ``field_name`` (``delta`` or ``message``)."""
    if not isinstance(payload, dict):
        return 0
    choices = payload.get("choices")
    if not isinstance(choices, list):
        return 0
    total = 0
    for choice in choices:
        if not isinstance(choice, dict):
            continue
        container = choice.get(field_name)
        if isinstance(container, dict):
            for key in ("content", "reasoning_content"):
                val = container.get(key)
                if isinstance(val, str):
                    total += len(val)
            tool_calls = container.get("tool_calls")
            if tool_calls:
                total += len(json.dumps(tool_calls, ensure_ascii=False))
        elif isinstance(choice.get("text"), str):
            total += len(choice["text"])
    return total


def extract_sse_delta_chars(line: str | bytes) -> int:
    """Count completion characters in a single SSE chunk line."""
    parsed = parse_sse_payload(line)
    if parsed is None:
        return 0
    return count_choice_chars(parsed, field_name="delta")


def estimate_prompt_tokens(parsed: dict[str, Any] | None, raw_body: bytes | None) -> int:
    """Conservative prompt token estimate (~3 chars/token) before admitting a request."""
    if isinstance(parsed, dict):
        if "messages" in parsed:
            text = json.dumps(parsed["messages"], ensure_ascii=False)
            return max(1, len(text) // 3)
        if "prompt" in parsed:
            text = json.dumps(parsed["prompt"], ensure_ascii=False)
            return max(1, len(text) // 3)
    if raw_body:
        return max(1, len(raw_body) // 3)
    return 1


def estimate_completion_tokens_json(data: bytes | str) -> int:
    """Estimate completion tokens from a JSON response body when usage is missing/invalid."""
    raw_len = len(data) if isinstance(data, bytes) else len(data.encode("utf-8"))
    parsed = parse_json_payload(data)
    if parsed is None:
        return max(1, raw_len // 4)
    total_chars = count_choice_chars(parsed, field_name="message")
    if total_chars > 0:
        return max(1, total_chars // 3)
    return max(1, raw_len // 4)


def estimate_completion_tokens_sse(completion_chars: int, raw_bytes: int) -> int:
    """Estimate completion tokens from accumulated SSE delta chars or raw SSE byte count."""
    if completion_chars > 0:
        return max(1, completion_chars // 3)
    return max(1, raw_bytes // 6)


class ResponseUsageTracker:
    """Best-effort OpenAI JSON/SSE usage and finish_reason tracker that never alters response bytes."""

    def __init__(self, *, track_estimates: bool = False) -> None:
        self._track_estimates = track_estimates
        self.usage: dict[str, int] | None = None
        self.finish_reasons: list[str] = []
        self.last_finish_reason: str = ""
        self.completion_chars = 0
        self.raw_sse_bytes = 0
        self.done_seen = False

    @property
    def input_tokens(self) -> int | None:
        return self.usage["prompt_tokens"] if self.usage is not None else None

    @property
    def output_tokens(self) -> int | None:
        return self.usage["completion_tokens"] if self.usage is not None else None

    @property
    def total_tokens(self) -> int | None:
        return self.usage["total_tokens"] if self.usage is not None else None

    @property
    def finish_reason(self) -> str:
        return self.finish_reasons[0] if self.finish_reasons else ""

    def ingest_payload(self, obj: Any, *, choice_field: str = "message") -> None:
        """Record validated usage, finish reasons, and (if enabled) output char count."""
        if not isinstance(obj, dict):
            return
        parsed_usage = extract_usage(obj.get("usage"))
        if parsed_usage is not None:
            self.usage = parsed_usage
        chunk_reasons = extract_finish_reasons(obj)
        if chunk_reasons:
            # Match HostLLMProxy's per-chunk first-choice, last-non-empty semantics.
            self.last_finish_reason = chunk_reasons[0]
            for fr in chunk_reasons:
                if fr not in self.finish_reasons:
                    self.finish_reasons.append(fr)
        if self._track_estimates:
            self.completion_chars += count_choice_chars(obj, field_name=choice_field)

    def ingest_json(self, raw: bytes | str) -> None:
        """Ingest a complete JSON response body."""
        obj = parse_json_payload(raw)
        if obj is not None:
            self.ingest_payload(obj, choice_field="message")

    def ingest_sse_line(self, raw_line: str | bytes) -> bool:
        """Ingest one SSE line. Returns True iff the line is a ``[DONE]`` marker."""
        if self._track_estimates:
            self.raw_sse_bytes += (
                len(raw_line) if isinstance(raw_line, bytes) else len(raw_line.encode("utf-8"))
            )
        payload_text = _extract_sse_data_text(raw_line)
        if not payload_text:
            return False
        if payload_text == "[DONE]":
            self.done_seen = True
            return True
        try:
            obj = json.loads(payload_text)
        except json.JSONDecodeError:
            return False
        if isinstance(obj, dict):
            self.ingest_payload(obj, choice_field="delta")
        return False

    def to_gen_ai_attrs(self) -> dict[str, Any]:
        """Return OpenTelemetry ``gen_ai.*`` attributes for observed valid usage and finish reasons."""
        attrs: dict[str, Any] = {}
        if self.usage is not None:
            attrs["gen_ai.usage.input_tokens"] = self.usage["prompt_tokens"]
            attrs["gen_ai.usage.output_tokens"] = self.usage["completion_tokens"]
        if self.finish_reasons:
            attrs["gen_ai.response.finish_reasons"] = list(self.finish_reasons)
        return attrs
