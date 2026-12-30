"""Typed Cartridge Proxy admin seam for swap requests and response validation (stdlib only)."""
from __future__ import annotations

import json
import urllib.error
import urllib.request
from collections import deque
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Protocol, runtime_checkable


def validate_swap_response(
    res: Any,
    *,
    expected_route: str,
    allow_unchanged: bool = False,
    expected_lora_name: str | None = None,
    require_lora_name: bool = True,
) -> dict[str, Any]:
    """Validate a Cartridge Proxy `/admin/swap` acknowledgment fail-closed."""
    if not isinstance(res, dict):
        raise RuntimeError(f"Swap returned non-object response: {type(res).__name__}")
    if res.get("error"):
        raise RuntimeError(f"Swap returned error: {res.get('error')}")
    if "ok" in res and res.get("ok") is not True:
        raise RuntimeError(f"Swap returned non-true ok field: {res.get('ok')!r}")
    ack_route = res.get("route")
    if not isinstance(ack_route, str) or ack_route != expected_route:
        raise RuntimeError(f"Swap route mismatch: expected {expected_route!r}, got {ack_route!r}")
    swapped = res.get("swapped")
    if not isinstance(swapped, bool):
        raise RuntimeError(f"Swap must return boolean 'swapped', got {type(swapped).__name__}")
    if swapped is True:
        if require_lora_name and not expected_lora_name:
            raise RuntimeError("Cannot validate swap acknowledgment without a known expected lora_name.")
        new_lora = res.get("new_lora")
        if require_lora_name and (not isinstance(new_lora, str) or not new_lora.strip()):
            raise RuntimeError("Swap acknowledgment missing required 'new_lora' identity.")
        if expected_lora_name is not None and new_lora != expected_lora_name:
            raise RuntimeError(
                f"Swap new_lora mismatch: expected {expected_lora_name!r}, got {new_lora!r}"
            )
        return res
    if allow_unchanged and res.get("reason") == "unchanged":
        if not expected_lora_name:
            raise RuntimeError("Cannot validate unchanged rollback without a known baseline lora_name.")
        lora_name = res.get("lora_name")
        if not isinstance(lora_name, str) or lora_name != expected_lora_name:
            raise RuntimeError(
                f"Unchanged rollback lora_name mismatch: expected {expected_lora_name!r}, got {lora_name!r}"
            )
        return res
    raise RuntimeError(f"Swap did not apply (reason={res.get('reason')!r})")


def _build_swap_payload(
    route: str,
    *,
    path: Path | str | None = None,
    uri: str | None = None,
    recipe: Path | str | None = None,
) -> dict[str, str]:
    """Build and validate a `/admin/swap` JSON request body with exactly one source."""
    if not isinstance(route, str) or not route.strip():
        raise ValueError("Swap route must be a non-empty string.")
    supplied = [
        ("path", path),
        ("uri", uri),
        ("recipe", recipe),
    ]
    present = [(key, val) for key, val in supplied if val is not None]
    if len(present) != 1:
        raise ValueError(
            "Exactly one of 'path', 'uri', or 'recipe' must be supplied to swap()."
        )
    key, raw_val = present[0]
    if key == "path":
        raw_str = str(raw_val).strip()
        if not raw_str:
            raise ValueError("Swap 'path' must be non-empty.")
        return {"route": route, "path": str(Path(raw_str).resolve())}
    raw_str = str(raw_val).strip()
    if not raw_str:
        raise ValueError(f"Swap {key!r} must be non-empty.")
    return {"route": route, key: raw_str}


@runtime_checkable
class CartridgeAdminClient(Protocol):
    """Protocol for Cartridge Proxy `/admin/swap` clients."""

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
        ...


class HttpCartridgeAdminClient:
    """Production HTTP adapter posting swaps to a Cartridge Proxy `/admin/swap` endpoint."""

    def __init__(
        self,
        proxy_admin_url: str,
        *,
        admin_token: str = "",
        timeout_s: float = 60.0,
    ) -> None:
        self.proxy_admin_url = proxy_admin_url.strip().rstrip("/")
        self._admin_token = admin_token.strip()
        self.timeout_s = float(timeout_s)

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
        body = _build_swap_payload(route, path=path, uri=uri, recipe=recipe)
        payload = json.dumps(body).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Content-Length": str(len(payload)),
        }
        if self._admin_token:
            headers["Authorization"] = f"Bearer {self._admin_token}"
        req = urllib.request.Request(
            f"{self.proxy_admin_url}/admin/swap",
            data=payload,
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                raw = resp.read().decode("utf-8")
                code = int(getattr(resp, "status", 200))
                if not (200 <= code < 300):
                    raise RuntimeError(f"Admin swap returned HTTP {code}: {raw}")
        except urllib.error.HTTPError as exc:
            err_body = ""
            try:
                err_body = exc.read().decode("utf-8", errors="replace")
            except Exception:  # noqa: BLE001
                pass
            raise RuntimeError(f"Admin swap returned HTTP {exc.code}: {err_body}") from exc
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"Admin swap returned non-JSON body: {exc}") from exc
        return validate_swap_response(
            parsed,
            expected_route=route,
            allow_unchanged=allow_unchanged,
            expected_lora_name=expected_lora_name,
            require_lora_name=require_lora_name,
        )


SwapResponder = Callable[..., dict[str, Any]] | dict[str, Any] | BaseException


class InMemoryCartridgeAdminClient:
    """In-memory test adapter recording swap calls and enforcing `validate_swap_response`."""

    def __init__(
        self,
        responses: Sequence[SwapResponder] | None = None,
        *,
        default_responder: Callable[..., dict[str, Any]] | None = None,
    ) -> None:
        self.calls: list[dict[str, Any]] = []
        self._queue: deque[SwapResponder] = deque(responses or ())
        self._default_responder = default_responder

    def queue_response(self, response: SwapResponder) -> None:
        """Append a scripted dict, callable, or exception to the response queue."""
        self._queue.append(response)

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
        payload = _build_swap_payload(route, path=path, uri=uri, recipe=recipe)
        resolved_path = Path(path) if path is not None else None
        self.calls.append(
            {
                "route": route,
                "path": resolved_path,
                "uri": uri,
                "recipe": recipe,
                "payload": payload,
                "expected_lora_name": expected_lora_name,
                "allow_unchanged": allow_unchanged,
                "require_lora_name": require_lora_name,
            }
        )
        if self._queue:
            nxt = self._queue.popleft()
            if isinstance(nxt, BaseException):
                raise nxt
            if callable(nxt):
                raw = nxt(
                    route,
                    path=resolved_path,
                    uri=uri,
                    recipe=recipe,
                    expected_lora_name=expected_lora_name,
                    allow_unchanged=allow_unchanged,
                    require_lora_name=require_lora_name,
                )
            else:
                raw = nxt
        elif self._default_responder is not None:
            raw = self._default_responder(
                route,
                path=resolved_path,
                uri=uri,
                recipe=recipe,
                expected_lora_name=expected_lora_name,
                allow_unchanged=allow_unchanged,
                require_lora_name=require_lora_name,
            )
        else:
            lora_name = expected_lora_name or f"{route}-inmem"
            raw = {"swapped": True, "route": route, "new_lora": lora_name}
        return validate_swap_response(
            raw,
            expected_route=route,
            allow_unchanged=allow_unchanged,
            expected_lora_name=expected_lora_name,
            require_lora_name=require_lora_name,
        )


__all__ = [
    "CartridgeAdminClient",
    "HttpCartridgeAdminClient",
    "InMemoryCartridgeAdminClient",
    "validate_swap_response",
]
