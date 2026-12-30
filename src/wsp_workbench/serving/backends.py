"""Runtime evaluation and hot-swap backends (Seam 3)."""
from __future__ import annotations

import json
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Protocol


class _SafeRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Strip Authorization on cross-host redirects and forbid HTTPS->HTTP downgrades."""

    def redirect_request(self, req: urllib.request.Request, fp: Any, code: int, msg: str, headers: Any, newurl: str) -> urllib.request.Request | None:
        resolved_url = urllib.parse.urljoin(req.full_url, newurl)
        old_parsed = urllib.parse.urlsplit(req.full_url)
        new_parsed = urllib.parse.urlsplit(resolved_url)
        if old_parsed.scheme == "https" and new_parsed.scheme != "https":
            raise urllib.error.HTTPError(resolved_url, code, "Refusing HTTPS->HTTP redirect", headers, fp)
        new_req = super().redirect_request(req, fp, code, msg, headers, resolved_url)
        old_origin = ((old_parsed.hostname or "").lower(), old_parsed.port or (443 if old_parsed.scheme == "https" else 80))
        new_origin = ((new_parsed.hostname or "").lower(), new_parsed.port or (443 if new_parsed.scheme == "https" else 80))
        if new_req is not None and old_origin != new_origin:
            new_req.remove_header("Authorization")
            new_req.headers.pop("Authorization", None)
            new_req.unredirected_hdrs.pop("Authorization", None)
        return new_req


_SAFE_OPENER = urllib.request.build_opener(_SafeRedirectHandler())


class EvalBackend(Protocol):
    def load_cartridge(self, name: str, path: Path | str) -> None:
        ...

    def generate(
        self,
        prompt: str,
        *,
        cartridge: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ) -> dict[str, Any]:
        ...


class VLLMHotSwapBackend:
    """OpenAI-compatible vLLM backend supporting zero-copy `/v1/load_lora_adapter` hot-swaps."""

    def __init__(
        self,
        base_url: str = "http://localhost:8000/v1",
        base_model: str = "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B",
        timeout: float = 180.0,
        api_key: str = "",
    ):
        parsed = urllib.parse.urlsplit(base_url.strip())
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            raise ValueError(f"Invalid backend URL {base_url!r}; expected http(s)://host[:port]/v1.")
        self.base_url = base_url.rstrip("/")
        self.base_model = base_model
        self.timeout = timeout
        self.api_key = api_key

    def _headers(self, *, content_type: str | None = None) -> dict[str, str]:
        headers: dict[str, str] = {}
        if content_type:
            headers["Content-Type"] = content_type
        if self.api_key and self.api_key != "EMPTY":
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def _get(self, path: str) -> tuple[int, str]:
        url = f"{self.base_url}{path}"
        req = urllib.request.Request(url, headers=self._headers(), method="GET")
        with _SAFE_OPENER.open(req, timeout=self.timeout) as resp:
            return resp.status, resp.read().decode("utf-8", errors="replace")

    def _post(self, path: str, payload: dict[str, Any]) -> tuple[int, str]:
        url = f"{self.base_url}{path}"
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers=self._headers(content_type="application/json"),
            method="POST",
        )
        with _SAFE_OPENER.open(req, timeout=self.timeout) as resp:
            return resp.status, resp.read().decode("utf-8", errors="replace")

    def list_models(self) -> list[str]:
        _, raw = self._get("/models")
        data = json.loads(raw)
        items = data.get("data") if isinstance(data, dict) else None
        if not isinstance(items, list):
            return []
        return [
            str(m["id"])
            for m in items
            if isinstance(m, dict) and isinstance(m.get("id"), str) and m["id"]
        ]

    def load_cartridge(self, name: str, path: Path | str, *, is_remote_hf: bool = False) -> None:
        lora_path = str(path) if is_remote_hf else str(Path(path).resolve())
        self._post(
            "/load_lora_adapter",
            {"lora_name": name, "lora_path": lora_path, "load_inplace": True},
        )

    def unload_cartridge(self, name: str) -> None:
        self._post("/unload_lora_adapter", {"lora_name": name})

    def generate(
        self,
        prompt: str,
        *,
        cartridge: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ) -> dict[str, Any]:
        t0 = time.monotonic()
        _, raw = self._post(
            "/chat/completions",
            {
                "model": cartridge or self.base_model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": temperature,
                "max_tokens": max_tokens,
            },
        )
        dt = time.monotonic() - t0
        data = json.loads(raw)
        choice = data["choices"][0]
        return {
            "text": choice["message"]["content"],
            "completion_tokens": (data.get("usage") or {}).get("completion_tokens", 0),
            "finish_reason": choice.get("finish_reason", "unknown"),
            "latency_s": round(dt, 3),
        }


class PeftTransformersBackend:
    """In-process Transformers + PEFT backend ideal for free Google Colab T4 notebooks."""

    def __init__(
        self,
        base_model_id_or_path: str | Path,
        device: str = "auto",
        torch_dtype: str = "auto",
    ):
        try:
            import torch
            from peft import PeftModel  # noqa: F401
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise ImportError(
                "PeftTransformersBackend requires optional deps: pip install 'wsp-workbench[compile,peft]'"
            ) from exc

        from wsp_workbench.weights.core import resolve_device, resolve_lora_dtype
        from wsp_workbench.weights.core import torch_dtype as _td

        self._torch = torch
        self._dev = resolve_device(device)
        resolved_dt = resolve_lora_dtype(torch_dtype, self._dev)
        self.tokenizer = AutoTokenizer.from_pretrained(str(base_model_id_or_path), trust_remote_code=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            str(base_model_id_or_path),
            torch_dtype=_td(resolved_dt),
            device_map="auto" if self._dev.type == "cuda" else None,
            trust_remote_code=True,
        )
        if self._dev.type != "cuda":
            self.model.to(self._dev)
        self._peft_wrapped = False
        self._loaded_adapters: set[str] = set()

    def load_cartridge(self, name: str, path: Path | str) -> None:
        from peft import PeftModel

        p = str(Path(path).resolve())
        if not self._peft_wrapped:
            self.model = PeftModel.from_pretrained(self.model, p, adapter_name=name)
            self._peft_wrapped = True
        elif name not in self._loaded_adapters:
            self.model.load_adapter(p, adapter_name=name)
        self._loaded_adapters.add(name)

    def generate(
        self,
        prompt: str,
        *,
        cartridge: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ) -> dict[str, Any]:
        messages = [{"role": "user", "content": prompt}]
        if hasattr(self.tokenizer, "apply_chat_template"):
            rendered = self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            inputs = self.tokenizer(rendered, add_special_tokens=False, return_tensors="pt").to(self.model.device)
        else:
            inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)

        prompt_len = int(inputs["input_ids"].shape[1])
        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": max_tokens,
            "do_sample": temperature > 0.0,
        }
        if temperature > 0.0:
            gen_kwargs["temperature"] = temperature
            gen_kwargs["top_p"] = 0.95

        t0 = time.monotonic()
        with self._torch.no_grad():
            if self._peft_wrapped:
                if cartridge is None:
                    with self.model.disable_adapter():
                        out = self.model.generate(**inputs, **gen_kwargs)
                else:
                    self.model.set_adapter(cartridge)
                    out = self.model.generate(**inputs, **gen_kwargs)
            else:
                out = self.model.generate(**inputs, **gen_kwargs)
        dt = time.monotonic() - t0
        gen_ids = out[0][prompt_len:]
        text = self.tokenizer.decode(gen_ids, skip_special_tokens=True)
        return {
            "text": text,
            "completion_tokens": int(gen_ids.numel()),
            "finish_reason": "length" if int(gen_ids.numel()) >= max_tokens else "stop",
            "latency_s": round(dt, 3),
        }
