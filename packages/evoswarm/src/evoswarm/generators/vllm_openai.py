"""OpenAI-compatible `LLMInterface` with optional vLLM `enable_thinking` control."""

from __future__ import annotations

import asyncio
import logging
from typing import Any

import httpx
from openevolve.llm.base import LLMInterface

from evoswarm.board import BoardEndpoint

logger = logging.getLogger(__name__)


class BudgetExceededError(RuntimeError):
    """Raised when `HostLLMProxy` rejects a request with HTTP 429 `budget_exceeded`."""


class VLLMOpenAILLM(LLMInterface):
    """Lightweight OpenEvolve `LLMInterface` for OpenAI-compatible & vLLM servers."""

    def __init__(
        self,
        *,
        model: str,
        api_base: str,
        api_key: str = "EMPTY",
        temperature: float = 0.7,
        max_tokens: int = 4096,
        timeout: float = 120.0,
        retries: int = 2,
        retry_delay: float = 2.0,
        enable_thinking: bool | None = None,
        board: BoardEndpoint | None = None,
    ) -> None:
        self.model = model
        self.api_base = api_base.rstrip("/")
        self.api_key = api_key
        self.temperature = float(temperature)
        self.max_tokens = int(max_tokens)
        self.timeout = float(timeout)
        self.retries = max(0, int(retries))
        self.retry_delay = float(retry_delay)
        self.enable_thinking = enable_thinking
        self.board = board
        self.last_usage: dict[str, int] | None = None

    async def generate(self, prompt: str, **kwargs: Any) -> str:
        system_message = str(kwargs.pop("system_message", "") or "")
        return await self.generate_with_context(
            system_message=system_message,
            messages=[{"role": "user", "content": prompt}],
            **kwargs,
        )

    async def generate_with_context(
        self, system_message: str, messages: list[dict[str, str]], **kwargs: Any
    ) -> str:
        formatted: list[dict[str, str]] = []
        if system_message:
            formatted.append({"role": "system", "content": system_message})
        copied_messages = [dict(m) for m in messages]
        if self.board is not None and copied_messages:
            digest = self.board.read_findings()
            if digest:
                note = f"\n\n## Shared Msgboard — Recent Team Notes\n{digest}"
                copied_messages[-1]["content"] = copied_messages[-1].get("content", "") + note
        formatted.extend(copied_messages)

        payload: dict[str, Any] = {
            "model": self.model,
            "messages": formatted,
            "temperature": kwargs.get("temperature", self.temperature),
            "max_tokens": kwargs.get("max_tokens", self.max_tokens),
        }
        if "seed" in kwargs and kwargs["seed"] is not None:
            payload["seed"] = kwargs["seed"]
        if self.enable_thinking is not None:
            payload["chat_template_kwargs"] = {"enable_thinking": self.enable_thinking}

        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        last_err: Exception | None = None
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            for attempt in range(self.retries + 1):
                try:
                    resp = await client.post(
                        f"{self.api_base}/chat/completions",
                        headers=headers,
                        json=payload,
                    )
                    if resp.status_code == 429 and "budget_exceeded" in (resp.text or ""):
                        raise BudgetExceededError("evoswarm token budget exceeded")
                    resp.raise_for_status()
                    data = resp.json()
                    usage = data.get("usage") or {}
                    p = int(usage.get("prompt_tokens", 0) or 0)
                    c = int(usage.get("completion_tokens", 0) or 0)
                    self.last_usage = {
                        "prompt_tokens": p,
                        "completion_tokens": c,
                        "total_tokens": int(usage.get("total_tokens", p + c) or (p + c)),
                    }
                    choices = data.get("choices") or []
                    if not choices:
                        return ""
                    content = (choices[0].get("message") or {}).get("content") or ""
                    return str(content)
                except (httpx.HTTPError, ValueError, KeyError) as exc:
                    last_err = exc
                    if attempt < self.retries:
                        logger.warning(
                            "VLLMOpenAILLM attempt %d/%d failed: %s",
                            attempt + 1,
                            self.retries + 1,
                            exc,
                        )
                        await asyncio.sleep(self.retry_delay)
        assert last_err is not None
        raise last_err


class VLLMOpenAIFactory:
    """Picklable factory for OpenEvolve `LLMModelConfig.init_client`.

    Intentionally a plain class (not a dataclass) so `dataclasses.asdict()`
    inside OpenEvolve's `ProcessParallelController` keeps it callable.
    """

    def __init__(
        self,
        *,
        enable_thinking: bool | None = None,
        max_tokens: int = 4096,
        temperature: float = 0.7,
        timeout: float = 120.0,
        board: BoardEndpoint | None = None,
    ) -> None:
        self.enable_thinking = enable_thinking
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.timeout = timeout
        self.board = board

    def __eq__(self, other: object) -> bool:
        return isinstance(other, VLLMOpenAIFactory) and self.__dict__ == other.__dict__

    def __call__(self, model_cfg: Any) -> VLLMOpenAILLM:
        return VLLMOpenAILLM(
            model=model_cfg.name,
            api_base=model_cfg.api_base,
            api_key=getattr(model_cfg, "api_key", None) or "EMPTY",
            temperature=(
                model_cfg.temperature
                if getattr(model_cfg, "temperature", None) is not None
                else self.temperature
            ),
            max_tokens=getattr(model_cfg, "max_tokens", None) or self.max_tokens,
            timeout=float(getattr(model_cfg, "timeout", None) or self.timeout),
            retries=int(getattr(model_cfg, "retries", None) or 2),
            retry_delay=float(getattr(model_cfg, "retry_delay", None) or 2.0),
            enable_thinking=self.enable_thinking,
            board=self.board,
        )
