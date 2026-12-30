"""Multi-channel upstream `msgboard` server + pure-stdlib sandbox CLI."""

from __future__ import annotations

import json
import logging
from argparse import Namespace
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# Pure-stdlib multi-channel CLI injected into sandboxes as `/workspace/.swarm/swarm-board`.
MULTI_BOARD_CLI_SCRIPT = """#!/usr/bin/env python3
import argparse, json, os, sys, time, urllib.error, urllib.parse, urllib.request, uuid
from pathlib import Path

SEQ_PATH = Path(os.environ.get("SWARM_BOARD_SEQ_FILE", "/tmp/swarm-board-seqs.json"))

def _env(name):
    val = os.environ.get(name, "").strip()
    if not val:
        print(f"error: missing env var {name}", file=sys.stderr)
        sys.exit(2)
    return val

def _channels():
    return json.loads(_env("SWARM_BOARD_CHANNELS_JSON"))

def _cid(name):
    ch = _channels()
    if name not in ch:
        print(f"error: unknown channel {name!r}; available={sorted(ch)}", file=sys.stderr)
        sys.exit(2)
    return ch[name]

def _req(method, path, body=None, timeout=15.0):
    base = _env("SWARM_BOARD_URL").rstrip("/")
    tok = _env("SWARM_BOARD_TOKEN")
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {"Authorization": f"Bearer {tok}", "Content-Type": "application/json"}
    if method == "POST":
        headers["Idempotency-Key"] = uuid.uuid4().hex
    req = urllib.request.Request(f"{base}{path}", data=data, method=method, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        print(f"HTTP {exc.code}: {detail}", file=sys.stderr)
        sys.exit(1)

def _load_seqs():
    try:
        return json.loads(SEQ_PATH.read_text(encoding="utf-8"))
    except Exception:
        return {}

def _save_seqs(seqs):
    try:
        SEQ_PATH.write_text(json.dumps(seqs), encoding="utf-8")
    except OSError:
        pass

def _fmt(msgs):
    out = []
    for m in msgs:
        sender = (m.get("sender") or {}).get("external_id") or "agent"
        out.append(f"#{m.get('seq', 0)} [{sender}] {m.get('body', '')}")
    return "\\n".join(out)

def _read(cid, after, limit, wait=0.0):
    q = urllib.parse.urlencode({"after": after, "limit": limit, "wait": wait})
    return _req("GET", f"/v1/channels/{cid}/messages?{q}", timeout=max(15.0, wait + 10.0))

def main():
    p = argparse.ArgumentParser(prog="swarm-board")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("channels", help="List available channels")
    sp = sub.add_parser("post", help="Post a message to a channel")
    sp.add_argument("channel")
    sp.add_argument("message", nargs="+")
    sr = sub.add_parser("read", help="Read messages from a channel")
    sr.add_argument("channel")
    sr.add_argument("--unread", action="store_true")
    sr.add_argument("--limit", type=int, default=25)
    sw = sub.add_parser("wait", help="Long-poll for new messages on a channel")
    sw.add_argument("channel")
    sw.add_argument("--timeout", type=float, default=20.0)
    sw.add_argument("--limit", type=int, default=25)
    args = p.parse_args()

    if args.cmd == "channels":
        print(json.dumps(sorted(_channels().keys())))
        return

    cid = _cid(args.channel)
    if args.cmd == "post":
        text = " ".join(args.message).strip()
        if not text:
            sys.exit(0)
        res = _req("POST", f"/v1/channels/{cid}/messages", {"body": text})
        print(f"posted #{res.get('seq', '?')} to #{args.channel}")
        return

    seqs = _load_seqs()
    key = str(args.channel)
    if args.cmd == "read":
        after = int(seqs.get(key, 0)) if args.unread else 0
        msgs = _read(cid, after, args.limit, wait=0.0).get("messages") or []
        if msgs:
            seqs[key] = max(int(m.get("seq", 0)) for m in msgs)
            _save_seqs(seqs)
            print(_fmt(msgs))
        else:
            print("(no new messages)")
        return

    if args.cmd == "wait":
        after = int(seqs.get(key, 0))
        deadline = time.monotonic() + max(1.0, args.timeout)
        while True:
            rem = max(0.0, deadline - time.monotonic())
            msgs = _read(cid, after, args.limit, wait=min(rem, 15.0)).get("messages") or []
            if msgs:
                seqs[key] = max(int(m.get("seq", 0)) for m in msgs)
                _save_seqs(seqs)
                print(_fmt(msgs))
                return
            if time.monotonic() >= deadline:
                print("(no new messages before timeout)")
                return
            time.sleep(0.2)

if __name__ == "__main__":
    main()
"""


class MultiChannelBoard:
    """Context manager hosting upstream `msgboard` with `#coord` plus per-Ensemble channels."""

    def __init__(
        self,
        data_dir: Path | str,
        *,
        channel_names: list[str] | tuple[str, ...],
        host: str = "0.0.0.0",
        port: int = 0,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.channel_names = tuple(dict.fromkeys(["coord", *channel_names]))
        self.host = host
        self.port = int(port)
        self._server: Any = None
        self.operator_token: str = ""
        self.channels: dict[str, int] = {}

    @property
    def url(self) -> str:
        if self._server is None:
            raise RuntimeError("MultiChannelBoard is not started")
        return str(self._server.url)

    @property
    def bound_port(self) -> int:
        from urllib.parse import urlsplit

        return int(urlsplit(self.url).port or 0)

    def __enter__(self) -> MultiChannelBoard:
        from msgboard.cli import cmd_init
        from msgboard.client import Client
        from msgboard.config import OPERATOR_TOKEN_FILE
        from msgboard.local import ThreadedServer

        token_path = self.data_dir / OPERATOR_TOKEN_FILE
        if not token_path.exists():
            self.data_dir.mkdir(parents=True, exist_ok=True)
            rc = cmd_init(Namespace(data_dir=str(self.data_dir)))
            if rc != 0:
                raise RuntimeError(f"msgboard init failed (rc={rc})")
        self.operator_token = token_path.read_text(encoding="utf-8").strip()
        self._server = ThreadedServer(self.data_dir, host=self.host, port=self.port)
        self._server.start()
        try:
            with Client(self.url, self.operator_token, timeout=10.0) as client:
                existing = {str(c["name"]): int(c["id"]) for c in client.list_channels()}
                for name in self.channel_names:
                    if name not in existing:
                        desc = (
                            "cross-squad coordination and verified solve announcements"
                            if name == "coord"
                            else f"working channel for {name}"
                        )
                        ch = client.create_channel(name, desc)
                        existing[name] = int(ch["id"])
                self.channels = {name: existing[name] for name in self.channel_names}
        except Exception:
            self._server.stop()
            self._server = None
            raise
        return self

    def __exit__(self, *exc: object) -> None:
        del exc
        if self._server is not None:
            self._server.stop()
            self._server = None

    def mint_agent_token(self, agent_name: str) -> str:
        from msgboard.client import Client

        with Client(self.url, self.operator_token, timeout=10.0) as operator:
            invite = operator.create_invite("agent", role="member", max_uses=1, label=agent_name)
        joined = Client.join(self.url, invite["code"], agent_name, display_name=agent_name)
        try:
            return str(joined.token)
        finally:
            joined.close()

    def post(self, channel: str, text: str) -> bool:
        from msgboard.client import Client

        cid = self.channels.get(channel)
        if cid is None:
            return False
        cleaned = " ".join((text or "").split())[:500]
        if not cleaned:
            return False
        try:
            with Client(self.url, self.operator_token, timeout=5.0, max_retries=1) as client:
                client.post(cid, cleaned)
            return True
        except Exception as exc:
            logger.debug("board post failed: %s", exc)
            return False

    def dump_all(self) -> dict[str, list[dict[str, Any]]]:
        from msgboard.client import Client

        out: dict[str, list[dict[str, Any]]] = {}
        try:
            with Client(self.url, self.operator_token, timeout=10.0) as client:
                for name, cid in self.channels.items():
                    cursor = 0
                    msgs: list[dict[str, Any]] = []
                    for _ in range(50):
                        page = client.read(cid, after=cursor, limit=100)
                        batch = list(page.get("messages") or [])
                        if not batch:
                            break
                        msgs.extend(batch)
                        nxt = max(int(m.get("seq", cursor)) for m in batch)
                        if nxt <= cursor or len(batch) < 100:
                            break
                        cursor = nxt
                    out[name] = msgs
        except Exception as exc:
            logger.debug("board dump failed: %s", exc)
        return out
