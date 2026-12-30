"""Offline unit and parity tests for the collaborative LWE swarm driver."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from ledger_server import LWELedgerServer
from multi_channel_board import MultiChannelBoard
from run_lwe_swarm import _expand_agents
from task_bundle import ensure_task_cache, evaluate_with_upstream_judge

from wsp_workbench.serving.swarm import load_swarm

_CACHE_DIR = Path(__file__).resolve().parents[3] / "scratch" / "lwe_collab_swarm" / "task_cache"


def test_swarm_manifests_validate_and_expand() -> None:
    expected = {
        "solo_1.yaml": (1, {"coord"}),
        "ensemble_4.yaml": (4, {"coord"}),
        "swarm_12.yaml": (12, {"sparse-squad", "dense-lattice-squad", "small-matrix-squad"}),
    }
    for fname, (count, channels) in expected.items():
        swarm = load_swarm(_THIS_DIR / "swarms" / fname)
        agents = _expand_agents(swarm)
        assert len(agents) == count
        assert {a["channel"] for a in agents} == channels
        assert len({a["agent_name"] for a in agents}) == count


def test_multi_channel_board_roundtrip(tmp_path: Path) -> None:
    pytest.importorskip("msgboard")
    with MultiChannelBoard(
        tmp_path / "board",
        channel_names=["sparse-squad", "dense-lattice-squad"],
        host="127.0.0.1",
        port=0,
    ) as board:
        assert set(board.channels) == {"coord", "sparse-squad", "dense-lattice-squad"}
        assert board.post("coord", "hello coord")
        assert board.post("sparse-squad", "claimed lwe_0001")
        tok = board.mint_agent_token("sparse-analyst")
        assert tok
        dump = board.dump_all()
        assert len(dump["coord"]) == 1
        assert len(dump["sparse-squad"]) == 1
        assert len(dump["dense-lattice-squad"]) == 0


def test_ledger_rejects_invalid_and_matches_upstream_judge(tmp_path: Path) -> None:
    if not (_CACHE_DIR / "repo" / "catalog.jsonl").exists():
        pytest.skip("FrontierCS-2 LWE task cache not downloaded locally")
    cache = ensure_task_cache(_CACHE_DIR)
    solved_notes: list[dict] = []
    snippet_notes: list[dict] = []
    ledger = LWELedgerServer(
        cache_dir=cache,
        out_dir=tmp_path / "run",
        auth_token="test-token",
        host="127.0.0.1",
        port=0,
        on_solve=solved_notes.append,
        on_snippet=snippet_notes.append,
    )
    ledger.register_agent("alpha", role="solver", ensemble="core-squad")

    # Unknown instance fails
    bad_id = ledger.submit(agent="alpha", instance_id="nope_9999", secret=[0, 1])
    assert bad_id["ok"] is False
    assert bad_id["code"] == "unknown_instance_id"

    # Malformed secret fails
    bad_type = ledger.submit(agent="alpha", instance_id="lwe_0001", secret=["x"])
    assert bad_type["ok"] is False
    assert bad_type["code"] == "invalid_secret"

    # Wrong witness vector fails in live ledger AND in upstream judge fixture
    inst = ledger._catalog.instances[0]
    wrong = [0] * inst.n
    bad_witness = ledger.submit(agent="alpha", instance_id=inst.instance_id, secret=wrong)
    assert bad_witness["ok"] is False
    assert ledger.status_snapshot()["solved_count"] == 0

    bad_file = tmp_path / "bad_solution.json"
    bad_file.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "solutions": [{"instance_id": inst.instance_id, "secret": wrong}],
            }
        ),
        encoding="utf-8",
    )
    bad_judge = evaluate_with_upstream_judge(cache, bad_file)
    assert bad_judge["metrics"]["solved_count"] == 0
    assert bad_judge["metrics"]["invalid_count"] == 1

    # Duplicate IDs in raw ledger must fail upstream judge too
    dup_file = tmp_path / "dup_solution.json"
    dup_file.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "solutions": [
                    {"instance_id": inst.instance_id, "secret": wrong},
                    {"instance_id": inst.instance_id, "secret": wrong},
                ],
            }
        ),
        encoding="utf-8",
    )
    dup_judge = evaluate_with_upstream_judge(cache, dup_file)
    assert dup_judge["metrics"]["solved_count"] == 0
    assert dup_judge["metrics"]["duplicate_count"] == 1

    # Claims + snippet roundtrip
    c1 = ledger.claim(agent="alpha", instance_id=inst.instance_id, ttl_s=60.0)
    assert c1["ok"] is True
    c2 = ledger.claim(agent="beta", instance_id=inst.instance_id, ttl_s=60.0)
    assert c2["ok"] is False and c2["code"] == "claimed_by_other"

    pub = ledger.publish_snippet(
        agent="alpha",
        name="solve_demo.py",
        content="print('hello solver')\n",
        summary="demo solver",
    )
    assert pub["ok"] is True
    assert len(snippet_notes) == 1
    got = ledger.get_snippet("solve_demo.py")
    assert got is not None and "hello solver" in got["content"]

    # Empty ledger matches upstream judge (0/200) and status_snapshot stays compact & sorted by n.
    snap = ledger.status_snapshot()
    assert len(json.dumps(snap, separators=(",", ":"))) < 4000
    for fam_data in snap["by_family"].values():
        sample = fam_data["unsolved_sample"]
        assert 1 <= len(sample) <= 5
        assert all(isinstance(item, str) and "(n=" in item for item in sample)
        ns = [int(item.split("(n=", 1)[1].split(",", 1)[0]) for item in sample]
        assert ns == sorted(ns)
    empty_judge = evaluate_with_upstream_judge(cache, ledger.solution_path)
    assert empty_judge["metrics"]["solved_count"] == 0
    assert empty_judge["metrics"]["invalid_count"] == 0
    assert empty_judge["score"] == 0.0
    assert len(solved_notes) == 0
