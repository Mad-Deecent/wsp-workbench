"""Optional live upstream `msgboard` bridge for peer-to-peer agent collaboration.

All `msgboard` imports are lazy so `evoswarm` works cleanly without `[legion]`.
Provides both:
- A pure-stdlib `BOARD_CLI_SCRIPT` injected into sandboxes (`post`, `read`, `wait`)
  with per-agent tokens so agents talk directly peer-to-peer on the shared board.
- Lightweight `post_finding` / `read_findings` helpers for air-gapped sandboxes.
"""

from __future__ import annotations

import logging
from argparse import Namespace
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# Pure-stdlib CLI injected into sandboxes as `<workspace>/.evoswarm/board.py`.
BOARD_CLI_SCRIPT = """#!/usr/bin/env python3
import argparse, json, os, sys, time, urllib.error, urllib.parse, urllib.request, uuid

SEQ_FILE = os.environ.get("MSGBOARD_SEQ_FILE", "/tmp/evoswarm-board.seq")

def _env(name):
    val = os.environ.get(name, "").strip()
    if not val:
        print(f"error: missing env var {name}", file=sys.stderr)
        sys.exit(2)
    return val

def _req(method, path, body=None, timeout=15.0):
    base = _env("MSGBOARD_URL").rstrip("/")
    tok = _env("MSGBOARD_TOKEN")
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {
        "Authorization": f"Bearer {tok}",
        "Content-Type": "application/json",
    }
    if method == "POST":
        headers["Idempotency-Key"] = uuid.uuid4().hex
    req = urllib.request.Request(
        f"{base}{path}",
        data=data,
        method=method,
        headers=headers,
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        print(f"HTTP {exc.code}: {detail}", file=sys.stderr)
        sys.exit(1)

def _load_seq():
    try:
        return int(open(SEQ_FILE, encoding="utf-8").read().strip() or "0")
    except (OSError, ValueError):
        return 0

def _save_seq(seq):
    try:
        with open(SEQ_FILE, "w", encoding="utf-8") as fh:
            fh.write(str(int(seq)))
    except OSError:
        pass

def _fmt(msgs):
    lines = []
    for m in msgs:
        sender = (m.get("sender") or {}).get("external_id") or "agent"
        lines.append(f"#{m.get('seq', 0)} [{sender}] {m.get('body', '')}")
    return "\\n".join(lines)

def _read(after, limit, wait=0.0):
    cid = _env("MSGBOARD_CHANNEL_ID")
    q = urllib.parse.urlencode({"after": after, "limit": limit, "wait": wait})
    return _req("GET", f"/v1/channels/{cid}/messages?{q}", timeout=max(15.0, wait + 10.0))

def main():
    p = argparse.ArgumentParser(prog="board")
    sub = p.add_subparsers(dest="cmd", required=True)
    sp = sub.add_parser("post")
    sp.add_argument("message", nargs="+")
    sr = sub.add_parser("read")
    sr.add_argument("--unread", action="store_true")
    sr.add_argument("--limit", type=int, default=20)
    sw = sub.add_parser("wait")
    sw.add_argument("--timeout", type=float, default=20.0)
    sw.add_argument("--limit", type=int, default=20)
    args = p.parse_args()

    if args.cmd == "post":
        cid = _env("MSGBOARD_CHANNEL_ID")
        text = " ".join(args.message).strip()
        if not text:
            sys.exit(0)
        res = _req("POST", f"/v1/channels/{cid}/messages", {"body": text})
        print(f"posted #{res.get('seq', '?')}")
        return

    if args.cmd == "read":
        after = _load_seq() if args.unread else 0
        page = _read(after, args.limit, wait=0.0)
        msgs = page.get("messages") or []
        if msgs:
            _save_seq(max(int(m.get("seq", 0)) for m in msgs))
            print(_fmt(msgs))
        else:
            print("(no new messages)")
        return

    if args.cmd == "wait":
        after = _load_seq()
        deadline = time.monotonic() + max(1.0, args.timeout)
        while True:
            rem = max(0.0, deadline - time.monotonic())
            page = _read(after, args.limit, wait=min(rem, 15.0))
            msgs = page.get("messages") or []
            if msgs:
                _save_seq(max(int(m.get("seq", 0)) for m in msgs))
                print(_fmt(msgs))
                return
            if time.monotonic() >= deadline:
                print("(no new messages before timeout)")
                return
            time.sleep(0.2)

if __name__ == "__main__":
    main()
"""


@dataclass(frozen=True)
class BoardEndpoint:
    """Picklable connection handle passed safely into worker processes."""

    url: str
    token: str
    general_channel_id: int
    timeout_s: float = 5.0

    def _client(self, token: str | None = None) -> Any:
        from msgboard.client import Client

        return Client(self.url, token or self.token, timeout=self.timeout_s, max_retries=2)

    def mint_agent_token(self, agent_name: str) -> str:
        """Create a single-use invite and join `agent_name`, returning its own token."""
        from msgboard.client import Client

        with self._client() as operator:
            invite = operator.create_invite("agent", role="member", max_uses=1, label=agent_name)
        joined = Client.join(self.url, invite["code"], agent_name, display_name=agent_name)
        try:
            return str(joined.token)
        finally:
            joined.close()

    def post_finding(self, label: str, text: str, *, max_chars: int = 2000) -> bool:
        """Post a normalized note to the shared channel (optional `max_chars` cap; `<= 0` disables)."""
        cleaned = " ".join((text or "").split())
        if max_chars > 0:
            cleaned = cleaned[:max_chars]
        if not cleaned:
            return False
        body = f"[{label}] {cleaned}"
        try:
            with self._client() as client:
                client.post(self.general_channel_id, body)
            return True
        except Exception as exc:  # noqa: BLE001 - never crash runs on board I/O
            logger.debug("msgboard post_finding failed: %s", exc)
            return False

    def _fetch_tail(
        self, limit: int, *, page_size: int = 100, max_pages: int = 50
    ) -> tuple[list[dict[str, Any]], int]:
        """Paginate forward from `after=0` and return `(newest_messages, total_count)`."""
        tail: deque[dict[str, Any]] = deque(maxlen=max(0, int(limit)))
        cursor = 0
        total = 0
        try:
            with self._client() as client:
                for _ in range(max_pages):
                    page = client.read(self.general_channel_id, after=cursor, limit=page_size)
                    msgs = list(page.get("messages") or [])
                    if not msgs:
                        break
                    total += len(msgs)
                    tail.extend(msgs)
                    next_cursor = max(int(m.get("seq", cursor)) for m in msgs)
                    if next_cursor <= cursor or len(msgs) < page_size:
                        break
                    cursor = next_cursor
            return list(tail), total
        except Exception as exc:  # noqa: BLE001
            logger.debug("msgboard read_messages failed: %s", exc)
            return [], 0

    def read_messages(self, limit: int = 20) -> list[dict[str, Any]]:
        """Read the newest `limit` messages from the shared channel."""
        msgs, _ = self._fetch_tail(limit)
        return msgs

    def read_findings(self, limit: int = 8, max_chars: int = 4000) -> str:
        """Return deduplicated newest messages as compact bullet lines."""
        messages = self.read_messages(limit=max(50, limit * 4))
        seen: set[str] = set()
        picked: list[str] = []
        for msg in reversed(messages):
            body = str(msg.get("body") or "").strip()
            if not body or body in seen:
                continue
            seen.add(body)
            picked.append(f"- {body}")
            if len(picked) >= limit:
                break
        if not picked:
            return ""
        picked.reverse()
        lines: list[str] = []
        used = 0
        for line in picked:
            cost = len(line) + (1 if lines else 0)
            if lines and used + cost > max_chars:
                break
            lines.append(line[:max_chars] if not lines else line)
            used += cost
        return "\n".join(lines)

    def stats(self) -> dict[str, int]:
        """Return total message count for summary reporting."""
        _, total = self._fetch_tail(0)
        return {"messages": total}


class EvoSwarmBoard:
    """Context manager hosting a local upstream `msgboard` server for one run."""

    def __init__(self, data_dir: Path | str, host: str = "127.0.0.1", port: int = 0) -> None:
        self.data_dir = Path(data_dir)
        self.host = host
        self.port = int(port)
        self._server: Any = None
        self.endpoint: BoardEndpoint | None = None

    def __enter__(self) -> BoardEndpoint:
        try:
            from msgboard.cli import cmd_init
            from msgboard.client import Client
            from msgboard.config import OPERATOR_TOKEN_FILE
            from msgboard.local import ThreadedServer
        except ImportError as exc:
            raise ImportError(
                "Install 'wsp-workbench[legion]' to enable --msgboard (missing `msgboard`)."
            ) from exc

        token_path = self.data_dir / OPERATOR_TOKEN_FILE
        if not token_path.exists():
            self.data_dir.mkdir(parents=True, exist_ok=True)
            rc = cmd_init(Namespace(data_dir=str(self.data_dir)))
            if rc != 0:
                raise RuntimeError(f"msgboard init failed for {self.data_dir} (rc={rc})")
        token = token_path.read_text(encoding="utf-8").strip()

        self._server = ThreadedServer(self.data_dir, host=self.host, port=self.port)
        self._server.start()
        try:
            with Client(self._server.url, token, timeout=10.0) as client:
                channels = {str(c["name"]): int(c["id"]) for c in client.list_channels()}
                if "general" not in channels:
                    ch = client.create_channel("general", "shared agent collaboration channel")
                    channels["general"] = int(ch["id"])
        except Exception:
            self._server.stop()
            self._server = None
            raise

        self.endpoint = BoardEndpoint(
            url=self._server.url,
            token=token,
            general_channel_id=channels["general"],
        )
        return self.endpoint

    def __exit__(self, *exc: object) -> None:
        del exc
        if self._server is not None:
            self._server.stop()
            self._server = None
