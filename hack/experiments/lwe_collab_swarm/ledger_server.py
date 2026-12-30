"""Thread-safe shared witness ledger, soft claim manager, and solver snippet store."""

from __future__ import annotations

import json
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable

from task_bundle import load_catalog_metadata, load_reference_catalog

_SNIPPET_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
_INSTANCE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
_MAX_SNIPPET_BYTES = 256 * 1024

# Pure-stdlib CLI injected into sandboxes as `/workspace/.swarm/lwe-ledger`.
LEDGER_CLI_SCRIPT = """#!/usr/bin/env python3
import argparse, json, os, sys, urllib.error, urllib.parse, urllib.request
from pathlib import Path

def _env(name):
    val = os.environ.get(name, "").strip()
    if not val:
        print(f"error: missing env var {name}", file=sys.stderr)
        sys.exit(2)
    return val

def _req(method, path, body=None, timeout=30.0):
    base = _env("SWARM_LEDGER_URL").rstrip("/")
    tok = _env("SWARM_LEDGER_TOKEN")
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {"Authorization": f"Bearer {tok}"}
    if data is not None:
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(f"{base}{path}", data=data, method=method, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        print(f"HTTP {exc.code}: {detail}", file=sys.stderr)
        sys.exit(1)

def _agent():
    return os.environ.get("SWARM_AGENT_NAME", "agent")

def _parse_secret(raw):
    raw = raw.strip()
    if raw.startswith("["):
        return json.loads(raw)
    return [int(x.strip(), 10) for x in raw.split(",") if x.strip()]

def main():
    p = argparse.ArgumentParser(prog="lwe-ledger")
    sub = p.add_subparsers(dest="cmd", required=True)

    st = sub.add_parser("status", help="Show solved count and per-family unsolved IDs")
    st.add_argument("--family", default="")
    st.add_argument("--matrix-kind", default="")
    st.add_argument("--limit", type=int, default=5)

    cl = sub.add_parser("claim", help="Soft-claim an instance to avoid duplicate work")
    cl.add_argument("instance_id")
    cl.add_argument("--ttl", type=float, default=300.0)

    sb = sub.add_parser("submit", help="Verify and submit a secret vector")
    sb.add_argument("instance_id")
    sb.add_argument("secret", help="Comma-separated ints or JSON int list")

    sf = sub.add_parser("submit-file", help="Submit one or more JSON entries from a file")
    sf.add_argument("path", help="JSON file: {instance_id, secret} or [{instance_id, secret}, ...]")

    sh = sub.add_parser("share", help="Publish a reusable solver script to teammates")
    sh.add_argument("name")
    sh.add_argument("path")
    sh.add_argument("--summary", default="")

    ls = sub.add_parser("list-snippets", help="List shared solver scripts")

    gs = sub.add_parser("get-snippet", help="Fetch a shared solver script")
    gs.add_argument("name")
    gs.add_argument("--out", default="")

    args = p.parse_args()
    if args.cmd == "status":
        q = {}
        if args.family:
            q["family"] = args.family
        if args.matrix_kind:
            q["matrix_kind"] = args.matrix_kind
        if args.limit:
            q["limit"] = str(args.limit)
        qs = ("?" + urllib.parse.urlencode(q)) if q else ""
        print(json.dumps(_req("GET", f"/status{qs}"), separators=(",", ":")))
    elif args.cmd == "claim":
        print(json.dumps(_req("POST", "/claim", {
            "agent": _agent(),
            "instance_id": args.instance_id,
            "ttl_s": args.ttl,
        }), indent=2))
    elif args.cmd == "submit":
        vec = _parse_secret(args.secret)
        print(json.dumps(_req("POST", "/submit", {
            "agent": _agent(),
            "instance_id": args.instance_id,
            "secret": vec,
        }), indent=2))
    elif args.cmd == "submit-file":
        payload = json.loads(Path(args.path).read_text(encoding="utf-8"))
        entries = payload if isinstance(payload, list) else [payload]
        results = []
        for entry in entries:
            res = _req("POST", "/submit", {
                "agent": _agent(),
                "instance_id": entry["instance_id"],
                "secret": entry["secret"],
            })
            results.append(res)
        print(json.dumps(results, indent=2))
    elif args.cmd == "share":
        content = Path(args.path).read_text(encoding="utf-8")
        print(json.dumps(_req("POST", "/snippets", {
            "agent": _agent(),
            "name": args.name,
            "summary": args.summary,
            "content": content,
        }), indent=2))
    elif args.cmd == "list-snippets":
        print(json.dumps(_req("GET", "/snippets"), indent=2))
    elif args.cmd == "get-snippet":
        res = _req("GET", f"/snippets/{urllib.parse.quote(args.name, safe='')}")
        if args.out:
            out_path = Path(args.out)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(res["content"], encoding="utf-8")
            print(json.dumps({"saved": str(out_path), "name": res["name"], "by": res["by"]}))
        else:
            sys.stdout.write(res["content"])

if __name__ == "__main__":
    main()
"""


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n"
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(raw, encoding="utf-8")
    tmp.replace(path)


class LWELedgerServer:
    """Thread-safe HTTP server backing collaborative LWE recovery and snippet sharing."""

    def __init__(
        self,
        *,
        cache_dir: Path,
        out_dir: Path,
        auth_token: str,
        host: str = "0.0.0.0",
        port: int = 0,
        on_solve: Callable[[dict[str, Any]], None] | None = None,
        on_snippet: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.solution_path = self.out_dir / "solution.json"
        self.events_path = self.out_dir / "ledger_events.jsonl"
        self.snippets_dir = self.out_dir / "snippets"
        self.snippets_dir.mkdir(parents=True, exist_ok=True)
        self.auth_token = auth_token
        self.host = host
        self.port = int(port)
        self._on_solve = on_solve
        self._on_snippet = on_snippet

        self._catalog = load_reference_catalog(self.cache_dir)
        self._meta = load_catalog_metadata(self.cache_dir)
        self._instance_ids = {inst.instance_id for inst in self._catalog.instances}
        self._lock = threading.Lock()
        self._started_at = time.monotonic()

        self._solutions: dict[str, list[int]] = {}
        self._solve_meta: dict[str, dict[str, Any]] = {}
        self._claims: dict[str, tuple[str, float]] = {}  # instance_id -> (agent, expires_mono)
        self._snippets: dict[str, dict[str, Any]] = {}
        self._snippet_fetches = 0
        self._duplicate_submissions = 0
        self._rejected_submissions = 0
        self._rejection_codes: dict[str, int] = {}
        self._agent_meta: dict[str, dict[str, str]] = {}

        if not self.solution_path.exists():
            _atomic_write_json(self.solution_path, {"schema_version": 1, "solutions": []})

        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    def register_agent(self, agent_name: str, *, role: str, ensemble: str) -> None:
        with self._lock:
            self._agent_meta[agent_name] = {"role": role, "ensemble": ensemble}

    def start(self) -> int:
        if self._server is not None:
            return int(self._server.server_address[1])
        self._started_at = time.monotonic()
        server = ThreadingHTTPServer((self.host, self.port), self._make_handler())
        server.daemon_threads = True
        self._server = server
        self._thread = threading.Thread(
            target=server.serve_forever,
            name="lwe-ledger-server",
            daemon=True,
        )
        self._thread.start()
        return int(server.server_address[1])

    def stop(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None

    @property
    def url(self) -> str:
        if self._server is None:
            raise RuntimeError("LWELedgerServer is not started")
        bound = int(self._server.server_address[1])
        display = "127.0.0.1" if self.host == "0.0.0.0" else self.host
        return f"http://{display}:{bound}"

    @property
    def bound_port(self) -> int:
        if self._server is None:
            raise RuntimeError("LWELedgerServer is not started")
        return int(self._server.server_address[1])

    def _append_event(self, event: dict[str, Any]) -> None:
        with self.events_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(event, sort_keys=True) + "\n")

    def _prune_claims_locked(self, now: float) -> None:
        expired = [k for k, (_ag, exp) in self._claims.items() if exp <= now]
        for k in expired:
            del self._claims[k]

    def status_snapshot(
        self,
        *,
        family_filter: str = "",
        matrix_kind_filter: str = "",
        limit: int = 5,
    ) -> dict[str, Any]:
        now = time.monotonic()
        with self._lock:
            self._prune_claims_locked(now)
            solved = set(self._solutions.keys())
            by_family: dict[str, dict[str, Any]] = {}
            by_matrix: dict[str, dict[str, Any]] = {}
            unsolved_candidates: dict[str, list[tuple[int, int, str, int]]] = {}
            for iid, info in self._meta.items():
                fam = info["family"]
                mk = info["matrix_kind"]
                if family_filter and family_filter not in fam:
                    continue
                if matrix_kind_filter and matrix_kind_filter != mk:
                    continue
                fb = by_family.setdefault(
                    fam, {"solved": 0, "total": 0, "unsolved_sample": [], "claimed": 0}
                )
                mb = by_matrix.setdefault(mk, {"solved": 0, "total": 0})
                fb["total"] += 1
                mb["total"] += 1
                if iid in solved:
                    fb["solved"] += 1
                    mb["solved"] += 1
                else:
                    if iid in self._claims:
                        fb["claimed"] += 1
                    else:
                        unsolved_candidates.setdefault(fam, []).append(
                            (info["n"], info["m"], iid, info["q"])
                        )
            cap = max(1, int(limit))
            for fam, cands in unsolved_candidates.items():
                cands.sort()
                by_family[fam]["unsolved_sample"] = [
                    f"{iid}(n={n},m={m},q={q})" for n, m, iid, q in cands[:cap]
                ]
            return {
                "solved_count": len(solved),
                "instance_count": len(self._instance_ids),
                "elapsed_s": round(now - self._started_at, 2),
                "active_claims": len(self._claims),
                "snippet_count": len(self._snippets),
                "by_matrix_kind": by_matrix,
                "by_family": by_family,
            }

    def claim(self, *, agent: str, instance_id: str, ttl_s: float = 300.0) -> dict[str, Any]:
        if instance_id not in self._instance_ids:
            return {"ok": False, "code": "unknown_instance_id", "instance_id": instance_id}
        now = time.monotonic()
        clamped_ttl = max(10.0, min(1800.0, float(ttl_s or 300.0)))
        with self._lock:
            self._prune_claims_locked(now)
            if instance_id in self._solutions:
                return {
                    "ok": False,
                    "code": "already_solved",
                    "instance_id": instance_id,
                    "solved_by": self._solve_meta.get(instance_id, {}).get("agent", ""),
                }
            existing = self._claims.get(instance_id)
            if existing is not None and existing[0] != agent:
                return {
                    "ok": False,
                    "code": "claimed_by_other",
                    "instance_id": instance_id,
                    "claimed_by": existing[0],
                    "expires_in_s": round(existing[1] - now, 1),
                }
            self._claims[instance_id] = (agent, now + clamped_ttl)
            return {
                "ok": True,
                "code": "claimed",
                "instance_id": instance_id,
                "agent": agent,
                "expires_in_s": clamped_ttl,
            }

    def submit(self, *, agent: str, instance_id: str, secret: Any) -> dict[str, Any]:
        now = time.monotonic()
        if not isinstance(instance_id, str) or not _INSTANCE_ID_RE.match(instance_id):
            with self._lock:
                self._rejected_submissions += 1
                self._rejection_codes["invalid_instance_id"] = (
                    self._rejection_codes.get("invalid_instance_id", 0) + 1
                )
            return {"ok": False, "code": "invalid_instance_id"}

        if instance_id not in self._instance_ids:
            with self._lock:
                self._rejected_submissions += 1
                self._rejection_codes["unknown_instance_id"] = (
                    self._rejection_codes.get("unknown_instance_id", 0) + 1
                )
            return {"ok": False, "code": "unknown_instance_id", "instance_id": instance_id}

        if (
            not isinstance(secret, list)
            or not secret
            or any(isinstance(x, bool) or not isinstance(x, int) for x in secret)
        ):
            with self._lock:
                self._rejected_submissions += 1
                self._rejection_codes["invalid_secret"] = (
                    self._rejection_codes.get("invalid_secret", 0) + 1
                )
            return {"ok": False, "code": "invalid_secret", "instance_id": instance_id}

        # Validate bounds matching upstream ledger limits before calling validate_secret.
        if len(secret) > 4096 or any(abs(x) > (1 << 63) - 1 for x in secret):
            with self._lock:
                self._rejected_submissions += 1
                self._rejection_codes["invalid_secret"] = (
                    self._rejection_codes.get("invalid_secret", 0) + 1
                )
            return {"ok": False, "code": "invalid_secret", "instance_id": instance_id}

        inst = self._catalog.get(instance_id)
        verdict = inst.validate_secret(tuple(secret))
        if not verdict.ok:
            code = str(getattr(verdict, "code", "invalid_witness"))
            with self._lock:
                self._rejected_submissions += 1
                self._rejection_codes[code] = self._rejection_codes.get(code, 0) + 1
                ameta = self._agent_meta.get(agent, {})
                self._append_event(
                    {
                        "event": "rejected",
                        "elapsed_s": round(now - self._started_at, 3),
                        "agent": agent,
                        "role": ameta.get("role", ""),
                        "ensemble": ameta.get("ensemble", ""),
                        "instance_id": instance_id,
                        "code": code,
                    }
                )
            return {
                "ok": False,
                "code": code,
                "instance_id": instance_id,
            }

        notify_payload: dict[str, Any] | None = None
        with self._lock:
            if instance_id in self._solutions:
                self._duplicate_submissions += 1
                return {
                    "ok": True,
                    "code": "already_solved",
                    "duplicate": True,
                    "instance_id": instance_id,
                    "solved_count": len(self._solutions),
                }
            self._solutions[instance_id] = list(secret)
            self._claims.pop(instance_id, None)
            ameta = self._agent_meta.get(agent, {})
            info = self._meta.get(instance_id, {})
            event = {
                "event": "solved",
                "elapsed_s": round(now - self._started_at, 3),
                "agent": agent,
                "role": ameta.get("role", ""),
                "ensemble": ameta.get("ensemble", ""),
                "instance_id": instance_id,
                "family": info.get("family", ""),
                "matrix_kind": info.get("matrix_kind", ""),
                "solved_count": len(self._solutions),
            }
            self._solve_meta[instance_id] = event
            ledger_doc = {
                "schema_version": 1,
                "solutions": [
                    {"instance_id": k, "secret": self._solutions[k]}
                    for k in sorted(self._solutions)
                ],
            }
            _atomic_write_json(self.solution_path, ledger_doc)
            self._append_event(event)
            notify_payload = dict(event)
            solved_count = len(self._solutions)

        if self._on_solve is not None and notify_payload is not None:
            try:
                self._on_solve(notify_payload)
            except Exception:
                pass
        return {
            "ok": True,
            "code": "accepted",
            "duplicate": False,
            "instance_id": instance_id,
            "solved_count": solved_count,
        }

    def publish_snippet(
        self, *, agent: str, name: str, content: str, summary: str = ""
    ) -> dict[str, Any]:
        if not isinstance(name, str) or not _SNIPPET_NAME_RE.match(name):
            return {"ok": False, "code": "invalid_snippet_name"}
        if not isinstance(content, str) or not content.strip():
            return {"ok": False, "code": "empty_snippet"}
        raw = content.encode("utf-8")
        if len(raw) > _MAX_SNIPPET_BYTES:
            return {"ok": False, "code": "snippet_too_large"}
        now = time.monotonic()
        with self._lock:
            ameta = self._agent_meta.get(agent, {})
            meta = {
                "name": name,
                "by": agent,
                "role": ameta.get("role", ""),
                "ensemble": ameta.get("ensemble", ""),
                "summary": " ".join((summary or "").split())[:240],
                "bytes": len(raw),
                "elapsed_s": round(now - self._started_at, 3),
            }
            (self.snippets_dir / name).write_text(content, encoding="utf-8")
            self._snippets[name] = meta
            self._append_event({"event": "snippet_shared", **meta})
        if self._on_snippet is not None:
            try:
                self._on_snippet(dict(meta))
            except Exception:
                pass
        return {"ok": True, **meta}

    def list_snippets(self) -> dict[str, Any]:
        with self._lock:
            return {"snippets": sorted(self._snippets.values(), key=lambda x: x["elapsed_s"])}

    def get_snippet(self, name: str) -> dict[str, Any] | None:
        if not _SNIPPET_NAME_RE.match(name):
            return None
        with self._lock:
            meta = self._snippets.get(name)
            if meta is None:
                return None
            content = (self.snippets_dir / name).read_text(encoding="utf-8")
            self._snippet_fetches += 1
            return {**meta, "content": content}

    def telemetry_summary(self) -> dict[str, Any]:
        with self._lock:
            by_agent: dict[str, int] = {}
            by_role: dict[str, int] = {}
            by_ensemble: dict[str, int] = {}
            by_family: dict[str, dict[str, int]] = {}
            for iid, info in self._meta.items():
                fam = info["family"]
                bucket = by_family.setdefault(fam, {"solved": 0, "total": 0})
                bucket["total"] += 1
                if iid in self._solutions:
                    bucket["solved"] += 1
            for meta in self._solve_meta.values():
                ag = meta.get("agent", "")
                rl = meta.get("role", "")
                en = meta.get("ensemble", "")
                by_agent[ag] = by_agent.get(ag, 0) + 1
                by_role[rl] = by_role.get(rl, 0) + 1
                by_ensemble[en] = by_ensemble.get(en, 0) + 1
            return {
                "solved_count": len(self._solutions),
                "instance_count": len(self._instance_ids),
                "duplicate_submissions": self._duplicate_submissions,
                "rejected_submissions": self._rejected_submissions,
                "rejection_codes": dict(self._rejection_codes),
                "snippet_count": len(self._snippets),
                "snippet_fetches": self._snippet_fetches,
                "solves_by_agent": by_agent,
                "solves_by_role": by_role,
                "solves_by_ensemble": by_ensemble,
                "by_family": by_family,
            }

    def _make_handler(self) -> type[BaseHTTPRequestHandler]:
        ledger = self

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def _send(self, code: int, payload: dict[str, Any]) -> None:
                raw = json.dumps(payload).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def _authorized(self) -> bool:
                auth = self.headers.get("Authorization", "")
                return auth == f"Bearer {ledger.auth_token}"

            def _read_json(self) -> dict[str, Any] | None:
                length = int(self.headers.get("Content-Length", "0") or 0)
                if length <= 0 or length > 2 * 1024 * 1024:
                    return None
                try:
                    data = json.loads(self.rfile.read(length).decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError):
                    return None
                return data if isinstance(data, dict) else None

            def do_GET(self) -> None:  # noqa: N802
                if self.path == "/healthz":
                    self._send(200, {"ok": True})
                    return
                if not self._authorized():
                    self._send(401, {"error": "unauthorized"})
                    return
                from urllib.parse import parse_qs, unquote, urlsplit

                parts = urlsplit(self.path)
                if parts.path == "/status":
                    q = parse_qs(parts.query)
                    fam = (q.get("family") or [""])[0]
                    mk = (q.get("matrix_kind") or [""])[0]
                    try:
                        lim = int((q.get("limit") or ["5"])[0])
                    except ValueError:
                        lim = 5
                    self._send(
                        200,
                        ledger.status_snapshot(
                            family_filter=fam,
                            matrix_kind_filter=mk,
                            limit=max(1, min(100, lim)),
                        ),
                    )
                    return
                if parts.path == "/snippets":
                    self._send(200, ledger.list_snippets())
                    return
                if parts.path.startswith("/snippets/"):
                    name = unquote(parts.path[len("/snippets/") :])
                    res = ledger.get_snippet(name)
                    if res is None:
                        self._send(404, {"error": "not_found"})
                    else:
                        self._send(200, res)
                    return
                self._send(404, {"error": "not_found"})

            def do_POST(self) -> None:  # noqa: N802
                if not self._authorized():
                    self._send(401, {"error": "unauthorized"})
                    return
                data = self._read_json()
                if data is None:
                    self._send(400, {"error": "invalid_json"})
                    return
                if self.path == "/claim":
                    res = ledger.claim(
                        agent=str(data.get("agent") or "agent"),
                        instance_id=str(data.get("instance_id") or ""),
                        ttl_s=float(data.get("ttl_s") or 300.0),
                    )
                    self._send(200 if res.get("ok") else 409, res)
                    return
                if self.path == "/submit":
                    res = ledger.submit(
                        agent=str(data.get("agent") or "agent"),
                        instance_id=str(data.get("instance_id") or ""),
                        secret=data.get("secret"),
                    )
                    self._send(200 if res.get("ok") else 400, res)
                    return
                if self.path == "/snippets":
                    res = ledger.publish_snippet(
                        agent=str(data.get("agent") or "agent"),
                        name=str(data.get("name") or ""),
                        content=str(data.get("content") or ""),
                        summary=str(data.get("summary") or ""),
                    )
                    self._send(200 if res.get("ok") else 400, res)
                    return
                self._send(404, {"error": "not_found"})

        return _Handler
