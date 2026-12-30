"""Tests for upstream `msgboard` peer-to-peer CLI and BoardEndpoint."""

from __future__ import annotations

import os
import pickle
import subprocess
import sys
from pathlib import Path

import pytest

from wsp_workbench.evolution.board import BOARD_CLI_SCRIPT, BoardEndpoint, EvoSwarmBoard


def test_real_msgboard_peer_to_peer_cli_and_pickle(tmp_path: Path) -> None:
    pytest.importorskip("msgboard")
    cli_path = tmp_path / "board.py"
    cli_path.write_text(BOARD_CLI_SCRIPT, encoding="utf-8")

    with EvoSwarmBoard(tmp_path / "board") as ep:
        assert isinstance(ep, BoardEndpoint)
        assert pickle.loads(pickle.dumps(ep)) == ep

        alice_tok = ep.mint_agent_token("alice")
        bob_tok = ep.mint_agent_token("bob")
        assert alice_tok and bob_tok and alice_tok != bob_tok

        env_a = {
            **os.environ,
            "MSGBOARD_URL": ep.url,
            "MSGBOARD_TOKEN": alice_tok,
            "MSGBOARD_CHANNEL_ID": str(ep.general_channel_id),
            "MSGBOARD_SEQ_FILE": str(tmp_path / "alice.seq"),
        }
        env_b = {
            **os.environ,
            "MSGBOARD_URL": ep.url,
            "MSGBOARD_TOKEN": bob_tok,
            "MSGBOARD_CHANNEL_ID": str(ep.general_channel_id),
            "MSGBOARD_SEQ_FILE": str(tmp_path / "bob.seq"),
        }

        p = subprocess.run(
            [sys.executable, str(cli_path), "post", "try", "simulated", "annealing"],
            env=env_a,
            capture_output=True,
            text=True,
            check=True,
        )
        assert "posted #" in p.stdout

        r = subprocess.run(
            [sys.executable, str(cli_path), "read", "--unread"],
            env=env_b,
            capture_output=True,
            text=True,
            check=True,
        )
        assert "[alice]" in r.stdout
        assert "try simulated annealing" in r.stdout

        r2 = subprocess.run(
            [sys.executable, str(cli_path), "read", "--unread"],
            env=env_b,
            capture_output=True,
            text=True,
            check=True,
        )
        assert "(no new messages)" in r2.stdout

        assert ep.post_finding("coord", "note from host")
        assert "[coord] note from host" in ep.read_findings()
        assert ep.stats() == {"messages": 2}


def test_msgboard_read_findings_returns_newest_past_50(tmp_path: Path) -> None:
    pytest.importorskip("msgboard")
    with EvoSwarmBoard(tmp_path / "board-tail") as ep:
        for i in range(1, 61):
            assert ep.post_finding("agent", f"finding-{i}")
        digest = ep.read_findings(limit=5)
        for idx in range(56, 61):
            assert f"finding-{idx}" in digest
        assert "finding-10\n" not in digest
        assert ep.stats() == {"messages": 60}


def test_msgboard_read_findings_keeps_newest_within_char_budget(tmp_path: Path) -> None:
    pytest.importorskip("msgboard")
    with EvoSwarmBoard(tmp_path / "board-budget") as ep:
        for i in range(1, 9):
            tag = f"finding-{i} "
            body = tag + ("x" * (2000 - len(tag)))
            assert ep.post_finding("agent", body, max_chars=2000)

        # Default max_chars=4000 holds only 1 full 2000-char entry (plus "- [agent] " prefix).
        digest = ep.read_findings(limit=8, max_chars=4000)
        assert "finding-8 " in digest
        assert "finding-1 " not in digest

        # When multiple newest entries fit, they are returned in chronological order.
        digest_two = ep.read_findings(limit=8, max_chars=5000)
        assert "finding-7 " in digest_two
        assert "finding-8 " in digest_two
        assert "finding-6 " not in digest_two
        assert digest_two.index("finding-7 ") < digest_two.index("finding-8 ")
