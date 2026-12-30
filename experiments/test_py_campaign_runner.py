#!/usr/bin/env python3
"""End-to-end offline tests for `experiments/py_campaign_runner.py` and wired callers."""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import threading
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import pytest

from wsp_workbench.evolution.evaluators.sandboxed import run_evaluator_local

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import py_canary_bank as pcb  # noqa: E402
import py_opt_harness as poh  # noqa: E402
import run_m42b_ext as ext  # noqa: E402
from campaign_core import CampaignSession, StaticArmSwapError  # noqa: E402
from py_campaign_runner import (  # noqa: E402
    ArmPolicy,
    BlockSpec,
    CampaignPorts,
    CampaignSpec,
    EvalOutcome,
    InMemoryCanaryPanelAdapter,
    InMemoryCartridgeAdminClient,
    InMemoryChatClient,
    InMemoryEvaluatorAdapter,
    InMemoryServedModelsClient,
    InMemoryStagingRepoStore,
    PromptTreatment,
    SubstratePythonEvaluatorAdapter,
    compute_attempt_seed,
    compute_incumbent_curve_metrics,
    compute_paired_summary,
    exact_paired_sign_flip_p,
    make_guarded_admin_swap,
    run_block,
    run_campaign,
)
from py_canary_bank import CanaryPanelOutcome, CanaryTaskScore  # noqa: E402


def _init_git_repo(repo: Path) -> None:
    repo.mkdir(parents=True, exist_ok=True)
    subprocess.check_call(["git", "-C", str(repo), "init", "-b", "main"], stdout=subprocess.DEVNULL)
    subprocess.check_call(["git", "-C", str(repo), "config", "user.name", "Test User"])
    subprocess.check_call(["git", "-C", str(repo), "config", "user.email", "test@example.com"])
    (repo / "README.md").write_text("clean\n", encoding="utf-8")
    subprocess.check_call(["git", "-C", str(repo), "add", "README.md"])
    subprocess.check_call(["git", "-C", str(repo), "commit", "-m", "init"], stdout=subprocess.DEVNULL)


def _dummy_prompt_builder(**kwargs: Any) -> str:
    return f"task={kwargs['task_name']} turn={kwargs['turn_idx']} best={kwargs['best_score']}"


def _dummy_recipe() -> dict[str, Any]:
    return {
        "schema_version": "wsp-recipe/v1",
        "global_alpha": 1.0,
        "donors": [
            {"name": "gguk2on-rlvr-math-8b", "weight": 1.0},
            {"name": "code-contests-20k-8b", "weight": 0.0},
            {"name": "nemotron-orchestrator-8b", "weight": 0.0},
        ],
    }


def _dummy_submit_tool() -> dict[str, Any]:
    return {"type": "function", "function": {"name": "submit_python_program", "parameters": {}}}


def _make_chat_reply(code: str, hyp: str = "test") -> tuple[dict[str, Any], dict[str, Any], str, float, str]:
    return (
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "tc-1",
                    "type": "function",
                    "function": {
                        "name": "submit_python_program",
                        "arguments": json.dumps({"hypothesis": hyp, "code": code}),
                    },
                }
            ],
        },
        {"prompt_tokens": 12, "completion_tokens": 24},
        "tool_calls",
        0.001,
        "",
    )


def _make_outcome(*, panel_id: int, promoted: bool, inc: int = 4, chal: int = 5) -> CanaryPanelOutcome:
    inc_tasks = [asdict(CanaryTaskScore(f"t{i}", "num_stability", 1, False, False, "ok")) for i in range(4)]
    chal_tasks = [
        asdict(CanaryTaskScore(f"t{i}", "num_stability", 2 if (promoted and i == 0) else 1, promoted and i == 0, False, "ok"))
        for i in range(4)
    ]
    return CanaryPanelOutcome(
        panel_id=panel_id,
        promoted=promoted,
        reason=f"{'promoted' if promoted else 'insufficient_gain'}:{inc}->{chal}",
        incumbent_total=inc,
        challenger_total=chal,
        incumbent_truncations=0,
        challenger_truncations=0,
        regressions=[],
        incumbent_tasks=inc_tasks,
        challenger_tasks=chal_tasks,
    )


def _make_ports(
    *,
    chat: InMemoryChatClient | None = None,
    evaluator: InMemoryEvaluatorAdapter | None = None,
    admin: InMemoryCartridgeAdminClient | None = None,
    staging: InMemoryStagingRepoStore | None = None,
    canary: InMemoryCanaryPanelAdapter | None = None,
) -> CampaignPorts:
    return CampaignPorts(
        chat=chat or InMemoryChatClient(),
        evaluator=evaluator or InMemoryEvaluatorAdapter(default_score=0.75),
        models=InMemoryServedModelsClient(["role/coding", "role/orch"]),
        admin=admin or InMemoryCartridgeAdminClient(),
        staging=staging or InMemoryStagingRepoStore(),
        canary=canary or InMemoryCanaryPanelAdapter(),
        proposer=poh.propose_telemetry_guided_mutation,
    )


class _FakeFanoutRunner:
    def __init__(self, stdout: str, stderr: str = "", returncode: int = 0) -> None:
        self.stdout = stdout
        self.stderr = stderr
        self.returncode = returncode
        self.calls: list[dict[str, Any]] = []

    def run(self, cmd: Any, *, input_text: str, timeout_s: float | None = None) -> subprocess.CompletedProcess[str]:
        self.calls.append({"cmd": list(cmd), "input_text": input_text, "timeout_s": timeout_s})
        return subprocess.CompletedProcess(list(cmd), self.returncode, self.stdout, self.stderr)


def test_campaign_spec_from_json_custom_prompt_treatment_end_to_end(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    _init_git_repo(repo)
    suffix = "\n\nKeep final reasoning concise and structured."
    cfg = {
        "schema": "wsp-prompt-ab/v1",
        "campaign_name": "prompt-ab-test",
        "task_name": "circle_packing",
        "block_wall_s": 0.15,
        "worker_count": 1,
        "stock_baseline_score": 0.3,
        "arms": {
            "baseline": {
                "mode": "static",
                "treatment": {
                    "name": "baseline",
                    "max_tokens": 2048,
                    "enable_thinking": True,
                    "temperature": 0.6,
                },
                "starting_coding_uri": "hf://org/base-code",
                "starting_orch_uri": "hf://org/base-orch",
            },
            "concise": {
                "mode": "static",
                "treatment": {
                    "name": "concise",
                    "system_prompt_suffix": suffix,
                    "max_tokens": 1024,
                    "enable_thinking": False,
                    "temperature": 0.2,
                    "extra_body": {"top_p": 0.9},
                },
                "starting_coding_uri": "hf://org/base-code",
                "starting_orch_uri": "hf://org/base-orch",
            },
        },
        "schedule": [
            {
                "block_id": "B0",
                "arm_id": "baseline",
                "pair_idx": 0,
                "within_pair_pos": 0,
                "pair_order": "BC",
                "base_seed": 1001,
            },
            {
                "block_id": "C0",
                "arm_id": "concise",
                "pair_idx": 0,
                "within_pair_pos": 1,
                "pair_order": "BC",
                "base_seed": 1001,
            },
        ],
    }
    cfg_path = tmp_path / "campaign.json"
    cfg_path.write_text(json.dumps(cfg), encoding="utf-8")

    spec = CampaignSpec.from_json(cfg_path)
    init_code = "def solve():\n    return 0\n"
    eval_src = "def evaluate(p): return {'combined_score': 0.3}\n"
    prereg = spec.to_prereg_dict(
        initial_program_sha256=hashlib.sha256(init_code.encode("utf-8")).hexdigest(),
        evaluator_sha256=hashlib.sha256(eval_src.encode("utf-8")).hexdigest(),
    )
    session = CampaignSession.open(
        out_dir=tmp_path / "out",
        config=prereg,
        repo_dir=repo,
        model_revision="model@rev1",
        image_digest="sha256:img1",
        seed=1001,
        wall_budget_s=spec.block_wall_s,
    )

    counter = {"n": 0}

    def _chat_responder(**kwargs: Any) -> tuple[dict[str, Any], dict[str, Any], str, float, str]:
        counter["n"] += 1
        return _make_chat_reply(f"def solve():\n    return {counter['n']}\n")

    chat = InMemoryChatClient(responder=_chat_responder)
    evaluator = InMemoryEvaluatorAdapter(
        responder=lambda _e, src: EvalOutcome(
            score=0.9 if "2" in src else 0.5,
            metrics={"combined_score": 0.9 if "2" in src else 0.5},
            wall_s=0.001,
            failed=False,
            error="",
        )
    )
    ports = _make_ports(chat=chat, evaluator=evaluator)

    summary = run_campaign(
        spec=spec,
        session=session,
        init_code=init_code,
        eval_src=eval_src,
        ports=ports,
        prereg=prereg,
        base_system_prompt="BASE_SYS",
        submit_tool=_dummy_submit_tool(),
        user_prompt_builder=_dummy_prompt_builder,
        starting_recipe=_dummy_recipe(),
    )

    baseline_calls = [c for c in chat.calls if c["system_prompt"] == "BASE_SYS"]
    concise_calls = [c for c in chat.calls if c["system_prompt"] == f"BASE_SYS{suffix}"]
    assert baseline_calls, "Expected baseline calls with unmodified base system prompt"
    assert concise_calls, "Expected concise calls with JSON-configured system_prompt_suffix"
    assert concise_calls[0]["max_tokens"] == 1024
    assert concise_calls[0]["enable_thinking"] is False
    assert concise_calls[0]["temperature"] == 0.2
    assert concise_calls[0]["extra_body"] == {"top_p": 0.9}
    assert session.manifest_path.is_file()
    paired = summary["paired_summary"]["paired_test"]
    assert paired is not None
    assert paired["conservative_p_plus1"] == exact_paired_sign_flip_p([paired["observed_mean"]])["conservative_p_plus1"]
    assert paired["conservative_p_plus1"] > 0.0


def test_campaign_spec_validation_rejects_invalid_configs() -> None:
    base_arm = {
        "mode": "static",
        "treatment": {"name": "std"},
    }
    base_block = {
        "block_id": "A1",
        "arm_id": "a",
        "pair_idx": 0,
        "within_pair_pos": 0,
        "pair_order": "AB",
        "base_seed": 7,
    }
    base = {
        "schema": "s/v1",
        "campaign_name": "c",
        "task_name": "circle_packing",
        "block_wall_s": 10.0,
        "worker_count": 1,
        "stock_baseline_score": 0.1,
        "arms": {"a": base_arm},
        "schedule": [base_block],
    }

    with pytest.raises(ValueError, match="unknown arm_id"):
        CampaignSpec.from_dict({**base, "schedule": [{**base_block, "arm_id": "missing"}]})

    with pytest.raises(ValueError, match="Duplicate block_id"):
        CampaignSpec.from_dict({**base, "schedule": [base_block, base_block]})

    with pytest.raises(ValueError, match="worker_count"):
        CampaignSpec.from_dict({**base, "worker_count": 0})

    with pytest.raises(ValueError, match="block_wall_s"):
        CampaignSpec.from_dict({**base, "block_wall_s": 0.0})

    with pytest.raises(ValueError, match="Invalid ArmPolicy.mode"):
        CampaignSpec.from_dict({**base, "arms": {"a": {**base_arm, "mode": "bogus"}}})

    with pytest.raises(ValueError, match="placebo_source"):
        CampaignSpec.from_dict(
            {
                **base,
                "arms": {"a": {**base_arm, "mode": "placebo_telemetry"}},
                "schedule": [base_block],
            }
        )

    with pytest.raises(ValueError, match="PromptTreatment.name"):
        PromptTreatment(name="   ")
    with pytest.raises(ValueError, match="max_tokens"):
        PromptTreatment(name="ok", max_tokens=0)
    with pytest.raises(ValueError, match="temperature"):
        PromptTreatment(name="ok", temperature=-0.1)


def test_run_block_accept_swaps_and_deletes_superseded_staging_repo(tmp_path: Path) -> None:
    spec = CampaignSpec(
        schema="s/v1",
        campaign_name="accept-test",
        task_name="circle_packing",
        block_wall_s=0.35,
        worker_count=1,
        stock_baseline_score=0.3,
        arms={
            "evo": ArmPolicy(
                arm_id="evo",
                mode="aligned_telemetry",
                starting_coding_uri="hf://org/base-code",
                starting_orch_uri="hf://org/base-orch",
                cadence_s=(0.02, 0.08),
            )
        },
        schedule=(
            BlockSpec(block_id="B1", arm_id="evo", pair_idx=0, within_pair_pos=0, pair_order="B", base_seed=42),
        ),
    )
    init_code = "def solve():\n    return 0\n"
    eval_src = "def evaluate(p): return {'combined_score': 0.3}\n"
    prereg = spec.to_prereg_dict(
        initial_program_sha256=hashlib.sha256(init_code.encode("utf-8")).hexdigest(),
        evaluator_sha256=hashlib.sha256(eval_src.encode("utf-8")).hexdigest(),
    )
    admin = InMemoryCartridgeAdminClient()
    staging = InMemoryStagingRepoStore()
    canary = InMemoryCanaryPanelAdapter(
        outcomes=[
            _make_outcome(panel_id=0, promoted=True, inc=4, chal=5),
            _make_outcome(panel_id=1, promoted=True, inc=5, chal=6),
        ]
    )
    ports = _make_ports(admin=admin, staging=staging, canary=canary)

    summary = run_block(
        spec=spec,
        block=spec.schedule[0],
        init_code=init_code,
        eval_src=eval_src,
        prereg=prereg,
        ports=ports,
        out_dir=tmp_path,
        staging_prefix="org/stage-",
        base_system_prompt="SYS",
        submit_tool=_dummy_submit_tool(),
        user_prompt_builder=_dummy_prompt_builder,
        starting_recipe=_dummy_recipe(),
    )
    assert summary["swaps_accepted"] == 2
    assert summary["swaps_rejected"] == 0
    assert len(staging.created) == 2
    # Both superseded tick-0 and final tick-1 staging repos are cleaned up.
    assert set(staging.deleted) == set(staging.created)
    swap_uris = [c["uri"] for c in admin.calls if c["route"] == "role/coding"]
    assert swap_uris[0] == "hf://org/base-code"
    assert swap_uris[1].startswith("hf://org/stage-")
    assert swap_uris[2].startswith("hf://org/stage-")
    assert swap_uris[-1] == "hf://org/base-code"


def test_run_block_reject_deletes_challenger_repo_and_rolls_back(tmp_path: Path) -> None:
    spec = CampaignSpec(
        schema="s/v1",
        campaign_name="reject-test",
        task_name="circle_packing",
        block_wall_s=0.2,
        worker_count=1,
        stock_baseline_score=0.3,
        arms={
            "evo": ArmPolicy(
                arm_id="evo",
                mode="aligned_telemetry",
                starting_coding_uri="hf://org/base-code",
                starting_orch_uri="hf://org/base-orch",
                cadence_s=(0.02,),
            )
        },
        schedule=(
            BlockSpec(block_id="B1", arm_id="evo", pair_idx=0, within_pair_pos=0, pair_order="B", base_seed=42),
        ),
    )
    init_code = "def solve():\n    return 0\n"
    eval_src = "def evaluate(p): return {'combined_score': 0.3}\n"
    prereg = spec.to_prereg_dict(
        initial_program_sha256=hashlib.sha256(init_code.encode("utf-8")).hexdigest(),
        evaluator_sha256=hashlib.sha256(eval_src.encode("utf-8")).hexdigest(),
    )
    admin = InMemoryCartridgeAdminClient()
    staging = InMemoryStagingRepoStore()
    canary = InMemoryCanaryPanelAdapter(outcomes=[_make_outcome(panel_id=0, promoted=False, inc=4, chal=4)])
    ports = _make_ports(admin=admin, staging=staging, canary=canary)

    summary = run_block(
        spec=spec,
        block=spec.schedule[0],
        init_code=init_code,
        eval_src=eval_src,
        prereg=prereg,
        ports=ports,
        out_dir=tmp_path,
        staging_prefix="org/stage-",
        base_system_prompt="SYS",
        submit_tool=_dummy_submit_tool(),
        user_prompt_builder=_dummy_prompt_builder,
        starting_recipe=_dummy_recipe(),
    )
    assert summary["swaps_accepted"] == 0
    assert summary["swaps_rejected"] == 1
    assert staging.deleted == staging.created
    assert [c["uri"] for c in admin.calls if c["route"] == "role/coding"] == [
        "hf://org/base-code",
        f"hf://{staging.created[0]}",
        "hf://org/base-code",
    ]


def test_run_block_failed_rollback_aborts_and_retains_active_repo(tmp_path: Path) -> None:
    spec = CampaignSpec(
        schema="s/v1",
        campaign_name="abort-test",
        task_name="circle_packing",
        block_wall_s=0.5,
        worker_count=1,
        stock_baseline_score=0.3,
        arms={
            "evo": ArmPolicy(
                arm_id="evo",
                mode="aligned_telemetry",
                starting_coding_uri="hf://org/base-code",
                starting_orch_uri="hf://org/base-orch",
                cadence_s=(0.02,),
            )
        },
        schedule=(
            BlockSpec(block_id="B1", arm_id="evo", pair_idx=0, within_pair_pos=0, pair_order="B", base_seed=42),
        ),
    )
    init_code = "def solve():\n    return 0\n"
    eval_src = "def evaluate(p): return {'combined_score': 0.3}\n"
    prereg = spec.to_prereg_dict(
        initial_program_sha256=hashlib.sha256(init_code.encode("utf-8")).hexdigest(),
        evaluator_sha256=hashlib.sha256(eval_src.encode("utf-8")).hexdigest(),
    )
    admin = InMemoryCartridgeAdminClient(
        responses=[
            {"swapped": True, "route": "role/coding", "new_lora": "base"},
            {"swapped": True, "route": "role/orch", "new_lora": "orch"},
            {"swapped": True, "route": "role/coding", "new_lora": "challenger"},
            RuntimeError("rollback rejected by proxy"),
            RuntimeError("proxy unreachable"),
        ]
    )
    staging = InMemoryStagingRepoStore()
    canary = InMemoryCanaryPanelAdapter(outcomes=[_make_outcome(panel_id=0, promoted=False, inc=4, chal=4)])
    ports = _make_ports(admin=admin, staging=staging, canary=canary)

    with pytest.raises(RuntimeError, match="rollback to hf://org/base-code failed"):
        run_block(
            spec=spec,
            block=spec.schedule[0],
            init_code=init_code,
            eval_src=eval_src,
            prereg=prereg,
            ports=ports,
            out_dir=tmp_path,
            staging_prefix="org/stage-",
            base_system_prompt="SYS",
            submit_tool=_dummy_submit_tool(),
            user_prompt_builder=_dummy_prompt_builder,
            starting_recipe=_dummy_recipe(),
        )
    assert len(staging.created) == 1
    assert staging.deleted == [], "Active staging repo MUST be retained when rollback fails"
    swap_log = [
        json.loads(ln) for ln in (tmp_path / "block_B1_swaps.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert swap_log[-1]["decision"] == "abort_rollback_failed"
    assert swap_log[-1]["retained_repo"] == staging.created[0]


def test_static_arm_swap_guard_fails_closed() -> None:
    admin = InMemoryCartridgeAdminClient()
    guarded = make_guarded_admin_swap("static", admin)
    with pytest.raises(StaticArmSwapError):
        guarded("role/coding", "hf://org/challenger")
    assert admin.calls == []


def test_resume_skips_matching_hash_and_rejects_drift(tmp_path: Path) -> None:
    spec = CampaignSpec(
        schema="s/v1",
        campaign_name="resume-test",
        task_name="circle_packing",
        block_wall_s=0.1,
        worker_count=1,
        stock_baseline_score=0.3,
        arms={
            "s": ArmPolicy(
                arm_id="s",
                mode="static",
                starting_coding_uri="hf://org/base-code",
                starting_orch_uri="hf://org/base-orch",
            )
        },
        schedule=(
            BlockSpec(block_id="S1", arm_id="s", pair_idx=0, within_pair_pos=0, pair_order="S", base_seed=9),
        ),
    )
    init_code = "def solve():\n    return 0\n"
    eval_src = "def evaluate(p): return {'combined_score': 0.3}\n"
    prereg = spec.to_prereg_dict(
        initial_program_sha256=hashlib.sha256(init_code.encode("utf-8")).hexdigest(),
        evaluator_sha256=hashlib.sha256(eval_src.encode("utf-8")).hexdigest(),
    )
    ports = _make_ports()
    first = run_block(
        spec=spec,
        block=spec.schedule[0],
        init_code=init_code,
        eval_src=eval_src,
        prereg=prereg,
        ports=ports,
        out_dir=tmp_path,
        base_system_prompt="SYS",
        submit_tool=_dummy_submit_tool(),
        user_prompt_builder=_dummy_prompt_builder,
        starting_recipe=_dummy_recipe(),
    )
    calls_after_first = len(ports.admin.calls)
    resumed = run_block(
        spec=spec,
        block=spec.schedule[0],
        init_code=init_code,
        eval_src=eval_src,
        prereg=prereg,
        ports=ports,
        out_dir=tmp_path,
        base_system_prompt="SYS",
        submit_tool=_dummy_submit_tool(),
        user_prompt_builder=_dummy_prompt_builder,
        starting_recipe=_dummy_recipe(),
    )
    assert resumed["run_id"] == first["run_id"]
    assert len(ports.admin.calls) == calls_after_first

    drifted_spec = CampaignSpec(
        schema="s/v1",
        campaign_name="resume-test",
        task_name="circle_packing",
        block_wall_s=0.2,
        worker_count=1,
        stock_baseline_score=0.3,
        arms=spec.arms,
        schedule=spec.schedule,
    )
    drifted_prereg = drifted_spec.to_prereg_dict(
        initial_program_sha256=hashlib.sha256(init_code.encode("utf-8")).hexdigest(),
        evaluator_sha256=hashlib.sha256(eval_src.encode("utf-8")).hexdigest(),
    )
    with pytest.raises(RuntimeError, match="config_sha256 mismatch"):
        run_block(
            spec=drifted_spec,
            block=drifted_spec.schedule[0],
            init_code=init_code,
            eval_src=eval_src,
            prereg=drifted_prereg,
            ports=ports,
            out_dir=tmp_path,
            base_system_prompt="SYS",
            submit_tool=_dummy_submit_tool(),
            user_prompt_builder=_dummy_prompt_builder,
            starting_recipe=_dummy_recipe(),
        )


def test_run_m42b_ext_opens_session_without_global_monkeypatching(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    _init_git_repo(repo)
    task_dir = tmp_path / "task"
    task_dir.mkdir()
    (task_dir / "initial_program.py").write_text("def solve(): return 1\n", encoding="utf-8")
    (task_dir / "evaluator.py").write_text("def evaluate(p): return {'combined_score': 0.37}\n", encoding="utf-8")
    bank_path = tmp_path / "bank.json"
    bank_path.write_text(json.dumps({"sources": {}}), encoding="utf-8")

    monkeypatch.setenv("WSP_TASK_DIR", str(task_dir))
    monkeypatch.setenv("WSP_PLACEBO_BANK", str(bank_path))
    orig_served = poh._served_model_ids
    ports = _make_ports()

    # Patch run_campaign only to skip 1800s wall clock while verifying real CampaignSession + CLI contract.
    captured: dict[str, Any] = {}

    def _fake_run_campaign(**kwargs: Any) -> dict[str, Any]:
        captured.update(kwargs)
        return {"ok": True}

    monkeypatch.setattr(ext, "run_campaign", _fake_run_campaign)
    rc = ext.main(
        [
            "--tag",
            "t1",
            "--proxy-url",
            "http://127.0.0.1:1/v1",
            "--admin-url",
            "http://127.0.0.1:2",
            "--vllm-models-url",
            "http://127.0.0.1:3/v1/models",
            "--out-dir",
            str(tmp_path / "out"),
            "--model-revision",
            "Qwen/Qwen3-8B@rev1",
            "--image-digest",
            "sha256:abc",
            "--repo-dir",
            str(repo),
        ],
        ports_override=ports,
    )
    assert rc == 0
    assert poh._served_model_ids is orig_served
    assert (tmp_path / "out" / "manifest.json").is_file()
    assert captured["ports"] is ports
    assert isinstance(captured["spec"], CampaignSpec)


def test_canary_bank_delegates_to_run_substrate_fanout_batch() -> None:
    tasks = pcb.get_panel_tasks(0)[:2]
    fake_stdout = json.dumps(
        {"id": "k0", "stdout": "CANARY_SCORE:2:ok\n", "stderr": "", "error": ""}
    ) + "\n"
    runner = _FakeFanoutRunner(fake_stdout)
    scores = pcb.grade_canary_batch_in_substrate(
        [
            ("k0", tasks[0], tasks[0].reference_code, False),
            ("k1", tasks[1], tasks[1].starter_code, True),
        ],
        atespace="test-space",
        runner=runner,
    )
    assert len(runner.calls) == 1
    assert "--atespace" in runner.calls[0]["cmd"]
    assert "test-space" in runner.calls[0]["cmd"]
    assert scores["k0"].score == 2 and scores["k0"].correct is True
    assert scores["k1"].score == 0 and scores["k1"].reason == "missing_result"
    assert scores["k1"].truncated is True


def test_substrate_evaluator_adapter_delegates_to_fanout_and_extracts_diag() -> None:
    payload = json.dumps({"metrics": {"combined_score": 0.0, "validity": 0.0}, "artifacts": {}})
    runner = _FakeFanoutRunner(
        json.dumps(
            {
                "id": "eval",
                "stdout": f"overlap detected between 0 and 1\nEVOSWARM_EVAL:{payload}\n",
                "stderr": "",
                "error": "",
            }
        )
        + "\n"
    )
    adapter = SubstratePythonEvaluatorAdapter(atespace="test-space", runner=runner)
    ev = adapter.evaluate("def evaluate(p): pass", "def solve(): pass")
    assert len(runner.calls) == 1
    assert ev.failed is True
    assert "overlap detected" in ev.error


def test_attempt_seed_worker_independent() -> None:
    s1 = compute_attempt_seed(41000, 7)
    s2 = compute_attempt_seed(41000, 7)
    s3 = compute_attempt_seed(41000, 8)
    assert s1 == s2
    assert s1 != s3


def test_exceptional_exit_missing_placebo_tick_restores_or_retains_repo(tmp_path: Path) -> None:
    spec = CampaignSpec(
        schema="s/v1",
        campaign_name="placebo-err",
        task_name="circle_packing",
        block_wall_s=0.5,
        worker_count=1,
        stock_baseline_score=0.3,
        arms={
            "p": ArmPolicy(
                arm_id="p",
                mode="placebo_telemetry",
                starting_coding_uri="hf://org/base-code",
                starting_orch_uri="hf://org/base-orch",
                cadence_s=(0.02, 0.08),
            )
        },
        schedule=(
            BlockSpec(
                block_id="P1",
                arm_id="p",
                pair_idx=0,
                within_pair_pos=0,
                pair_order="P",
                base_seed=42,
                placebo_source="A1",
            ),
        ),
    )
    init_code = "def solve():\n    return 0\n"
    eval_src = "def evaluate(p): return {'combined_score': 0.3}\n"
    prereg = spec.to_prereg_dict(
        initial_program_sha256=hashlib.sha256(init_code.encode("utf-8")).hexdigest(),
        evaluator_sha256=hashlib.sha256(eval_src.encode("utf-8")).hexdigest(),
    )
    # Bank only has tick 0; tick 1 raises IndexError after tick 0 promoted a challenger repo!
    bank = {
        "sources": {
            "A1": [
                {
                    "tick_idx": 0,
                    "tick_s": 0.02,
                    "window_stats": {
                        "window_n": 1,
                        "truncation_rate": 0.0,
                        "error_rate": 0.0,
                        "stagnant": False,
                        "gmm_outlier": False,
                        "best_score": 0.3,
                        "score_delta": 0.0,
                    },
                }
            ]
        }
    }

    # Case A: baseline restoration succeeds -> repo cleaned up and IndexError propagated.
    admin_ok = InMemoryCartridgeAdminClient()
    staging_ok = InMemoryStagingRepoStore()
    canary_ok = InMemoryCanaryPanelAdapter(outcomes=[_make_outcome(panel_id=0, promoted=True, inc=4, chal=5)])
    with pytest.raises(IndexError):
        run_block(
            spec=spec,
            block=spec.schedule[0],
            init_code=init_code,
            eval_src=eval_src,
            prereg=prereg,
            ports=_make_ports(admin=admin_ok, staging=staging_ok, canary=canary_ok),
            out_dir=tmp_path / "ok",
            placebo_bank=bank,
            staging_prefix="org/stage-",
            base_system_prompt="SYS",
            submit_tool=_dummy_submit_tool(),
            user_prompt_builder=_dummy_prompt_builder,
            starting_recipe=_dummy_recipe(),
        )
    assert len(staging_ok.created) == 1
    assert staging_ok.deleted == staging_ok.created
    assert [c["uri"] for c in admin_ok.calls if c["route"] == "role/coding"][-1] == "hf://org/base-code"

    # Case B: baseline restoration fails -> active repo RETAINED!
    admin_fail = InMemoryCartridgeAdminClient(
        responses=[
            {"swapped": True, "route": "role/coding", "new_lora": "base"},
            {"swapped": True, "route": "role/orch", "new_lora": "orch"},
            {"swapped": True, "route": "role/coding", "new_lora": "challenger"},
            RuntimeError("proxy down on restore"),
        ]
    )
    staging_fail = InMemoryStagingRepoStore()
    canary_fail = InMemoryCanaryPanelAdapter(outcomes=[_make_outcome(panel_id=0, promoted=True, inc=4, chal=5)])
    with pytest.raises(RuntimeError, match="final route reset to hf://org/base-code failed"):
        run_block(
            spec=spec,
            block=spec.schedule[0],
            init_code=init_code,
            eval_src=eval_src,
            prereg=prereg,
            ports=_make_ports(admin=admin_fail, staging=staging_fail, canary=canary_fail),
            out_dir=tmp_path / "fail",
            placebo_bank=bank,
            staging_prefix="org/stage-",
            base_system_prompt="SYS",
            submit_tool=_dummy_submit_tool(),
            user_prompt_builder=_dummy_prompt_builder,
            starting_recipe=_dummy_recipe(),
        )
    assert len(staging_fail.created) == 1
    assert staging_fail.deleted == []


def test_exceptional_exit_worker_crash_after_accept_restores_or_retains_repo(tmp_path: Path) -> None:
    spec = CampaignSpec(
        schema="s/v1",
        campaign_name="worker-err",
        task_name="circle_packing",
        block_wall_s=0.8,
        worker_count=1,
        stock_baseline_score=0.3,
        arms={
            "evo": ArmPolicy(
                arm_id="evo",
                mode="aligned_telemetry",
                starting_coding_uri="hf://org/base-code",
                starting_orch_uri="hf://org/base-orch",
                cadence_s=(0.02, 0.5),
            )
        },
        schedule=(
            BlockSpec(block_id="B1", arm_id="evo", pair_idx=0, within_pair_pos=0, pair_order="B", base_seed=42),
        ),
    )
    init_code = "def solve():\n    return 0\n"
    eval_src = "def evaluate(p): return {'combined_score': 0.3}\n"
    prereg = spec.to_prereg_dict(
        initial_program_sha256=hashlib.sha256(init_code.encode("utf-8")).hexdigest(),
        evaluator_sha256=hashlib.sha256(eval_src.encode("utf-8")).hexdigest(),
    )

    def _run_case(out_dir: Path, admin: InMemoryCartridgeAdminClient) -> tuple[InMemoryStagingRepoStore, BaseException | None]:
        promoted_evt = threading.Event()
        seq = {"n": 0}

        def _chat_resp(**_kwargs: Any) -> tuple[dict[str, Any], dict[str, Any], str, float, str]:
            seq["n"] += 1
            if promoted_evt.is_set():
                raise RuntimeError("boom inside worker")
            time.sleep(0.01)
            return _make_chat_reply(f"def solve():\n    return {seq['n']}\n")

        def _eval_resp(_e: str, _src: str) -> EvalOutcome:
            return EvalOutcome(score=0.5, metrics={"combined_score": 0.5}, wall_s=0.001, failed=False, error="")

        staging = InMemoryStagingRepoStore()
        orig_upload = staging.compile_and_upload

        def _upload_and_signal(recipe: dict[str, Any], repo_id: str, *, on_repo_created: Any = None) -> tuple[float, float, str]:
            res = orig_upload(recipe, repo_id, on_repo_created=on_repo_created)
            promoted_evt.set()
            return res

        staging.compile_and_upload = _upload_and_signal  # type: ignore[method-assign]
        canary = InMemoryCanaryPanelAdapter(outcomes=[_make_outcome(panel_id=0, promoted=True, inc=4, chal=5)])
        ports = _make_ports(
            chat=InMemoryChatClient(responder=_chat_resp),
            evaluator=InMemoryEvaluatorAdapter(responder=_eval_resp),
            admin=admin,
            staging=staging,
            canary=canary,
        )
        raised: BaseException | None = None
        try:
            run_block(
                spec=spec,
                block=spec.schedule[0],
                init_code=init_code,
                eval_src=eval_src,
                prereg=prereg,
                ports=ports,
                out_dir=out_dir,
                staging_prefix="org/stage-",
                base_system_prompt="SYS",
                submit_tool=_dummy_submit_tool(),
                user_prompt_builder=_dummy_prompt_builder,
                starting_recipe=_dummy_recipe(),
            )
        except BaseException as exc:  # noqa: BLE001
            raised = exc
        return staging, raised

    admin_ok = InMemoryCartridgeAdminClient()
    staging_ok, exc_ok = _run_case(tmp_path / "ok", admin_ok)
    assert isinstance(exc_ok, RuntimeError) and "boom inside worker" in str(exc_ok)
    assert len(staging_ok.created) == 1
    assert staging_ok.deleted == staging_ok.created
    assert [c["uri"] for c in admin_ok.calls if c["route"] == "role/coding"][-1] == "hf://org/base-code"

    admin_fail = InMemoryCartridgeAdminClient(
        responses=[
            {"swapped": True, "route": "role/coding", "new_lora": "base"},
            {"swapped": True, "route": "role/orch", "new_lora": "orch"},
            {"swapped": True, "route": "role/coding", "new_lora": "challenger"},
            RuntimeError("proxy unreachable"),
        ]
    )
    staging_fail, exc_fail = _run_case(tmp_path / "fail", admin_fail)
    assert isinstance(exc_fail, RuntimeError) and "final route reset" in str(exc_fail)
    assert len(staging_fail.created) == 1
    assert staging_fail.deleted == []


def test_late_completion_excluded_from_primary_best_score_and_curve(tmp_path: Path) -> None:
    curve = compute_incumbent_curve_metrics(
        [(1.0, 0.5), (11.0, 0.99)],
        parent_score=0.3,
        wall_budget_s=10.0,
    )
    assert curve["terminal_best_score"] == 0.5

    spec = CampaignSpec(
        schema="s/v1",
        campaign_name="late-test",
        task_name="circle_packing",
        block_wall_s=0.10,
        worker_count=1,
        stock_baseline_score=0.3,
        arms={
            "s": ArmPolicy(
                arm_id="s",
                mode="static",
                starting_coding_uri="hf://org/base-code",
                starting_orch_uri="hf://org/base-orch",
            )
        },
        schedule=(
            BlockSpec(block_id="S1", arm_id="s", pair_idx=0, within_pair_pos=0, pair_order="S", base_seed=7),
        ),
    )
    init_code = "def solve():\n    return 0\n"
    eval_src = "def evaluate(p): return {'combined_score': 0.3}\n"
    prereg = spec.to_prereg_dict(
        initial_program_sha256=hashlib.sha256(init_code.encode("utf-8")).hexdigest(),
        evaluator_sha256=hashlib.sha256(eval_src.encode("utf-8")).hexdigest(),
    )
    called = {"n": 0}

    def _chat_resp(**_kwargs: Any) -> tuple[dict[str, Any], dict[str, Any], str, float, str]:
        called["n"] += 1
        return _make_chat_reply(f"def solve():\n    return {called['n']}\n")

    def _slow_eval(_e: str, _src: str) -> EvalOutcome:
        time.sleep(0.18)
        return EvalOutcome(score=0.99, metrics={"combined_score": 0.99}, wall_s=0.18, failed=False, error="")

    summary = run_block(
        spec=spec,
        block=spec.schedule[0],
        init_code=init_code,
        eval_src=eval_src,
        prereg=prereg,
        ports=_make_ports(
            chat=InMemoryChatClient(responder=_chat_resp),
            evaluator=InMemoryEvaluatorAdapter(responder=_slow_eval),
        ),
        out_dir=tmp_path,
        base_system_prompt="SYS",
        submit_tool=_dummy_submit_tool(),
        user_prompt_builder=_dummy_prompt_builder,
        starting_recipe=_dummy_recipe(),
    )
    assert summary["best_score"] == 0.3
    assert summary["curve"]["terminal_best_score"] == 0.3
    assert summary["late_completions"] == 1
    assert summary["late_best_score"] == 0.99
    events = [
        json.loads(ln) for ln in (tmp_path / "block_S1_events.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert events[-1]["late_after_budget"] is True


def test_invalid_pairing_rejected_and_order_invariant() -> None:
    arm_a = ArmPolicy(arm_id="a", mode="static")
    arm_b = ArmPolicy(arm_id="b", mode="static")
    b0_a = BlockSpec(block_id="A0", arm_id="a", pair_idx=0, within_pair_pos=0, pair_order="AB", base_seed=10)
    b0_b = BlockSpec(block_id="B0", arm_id="b", pair_idx=0, within_pair_pos=1, pair_order="AB", base_seed=10)
    b1_a = BlockSpec(block_id="A1", arm_id="a", pair_idx=1, within_pair_pos=0, pair_order="AB", base_seed=20)
    b1_b = BlockSpec(block_id="B1", arm_id="b", pair_idx=1, within_pair_pos=1, pair_order="AB", base_seed=20)

    # Duplicate (pair_idx, arm_id) rejected at spec level.
    with pytest.raises(ValueError, match="Duplicate \\(pair_idx, arm_id\\)"):
        CampaignSpec(
            schema="s/v1",
            campaign_name="dup",
            task_name="circle_packing",
            block_wall_s=1.0,
            worker_count=1,
            arms={"a": arm_a, "b": arm_b},
            schedule=(
                b0_a,
                BlockSpec(block_id="A0b", arm_id="a", pair_idx=0, within_pair_pos=1, pair_order="AB", base_seed=10),
            ),
            stock_baseline_score=0.1,
        )

    # Incomplete pair rejected at spec level.
    with pytest.raises(ValueError, match="Incomplete pair 0"):
        CampaignSpec(
            schema="s/v1",
            campaign_name="inc",
            task_name="circle_packing",
            block_wall_s=1.0,
            worker_count=1,
            arms={"a": arm_a, "b": arm_b},
            schedule=(b0_a,),
            stock_baseline_score=0.1,
        )

    # Mismatched base_seed within pair rejected at spec level.
    with pytest.raises(ValueError, match="Mismatched base_seed"):
        CampaignSpec(
            schema="s/v1",
            campaign_name="seed",
            task_name="circle_packing",
            block_wall_s=1.0,
            worker_count=1,
            arms={"a": arm_a, "b": arm_b},
            schedule=(
                b0_a,
                BlockSpec(block_id="B0", arm_id="b", pair_idx=0, within_pair_pos=1, pair_order="AB", base_seed=99),
            ),
            stock_baseline_score=0.1,
        )

    spec = CampaignSpec(
        schema="s/v1",
        campaign_name="ok",
        task_name="circle_packing",
        block_wall_s=1.0,
        worker_count=1,
        arms={"a": arm_a, "b": arm_b},
        schedule=(b0_a, b0_b, b1_a, b1_b),
        stock_baseline_score=0.1,
    )
    rows = [
        {"block_id": "A0", "arm_id": "a", "pair_idx": 0, "pair_base_seed": 10, "best_score": 0.7},
        {"block_id": "B0", "arm_id": "b", "pair_idx": 0, "pair_base_seed": 10, "best_score": 0.4},
        {"block_id": "A1", "arm_id": "a", "pair_idx": 1, "pair_base_seed": 20, "best_score": 0.8},
        {"block_id": "B1", "arm_id": "b", "pair_idx": 1, "pair_base_seed": 20, "best_score": 0.5},
    ]
    assert compute_paired_summary(spec, rows) == compute_paired_summary(spec, list(reversed(rows)))

    with pytest.raises(ValueError, match="Duplicate \\(pair_idx, arm_id\\)"):
        compute_paired_summary(spec, [rows[0], rows[0]])
    with pytest.raises(ValueError, match="Incomplete pair 0"):
        compute_paired_summary(spec, [rows[0]])
    with pytest.raises(ValueError, match="Mismatched base_seed"):
        compute_paired_summary(spec, [rows[0], {**rows[1], "pair_base_seed": 999}])


def test_run_campaign_verifies_supplied_prereg_hashes(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    _init_git_repo(repo)
    spec = CampaignSpec(
        schema="s/v1",
        campaign_name="hash-check",
        task_name="circle_packing",
        block_wall_s=0.1,
        worker_count=1,
        stock_baseline_score=0.3,
        arms={"s": ArmPolicy(arm_id="s", mode="static")},
        schedule=(
            BlockSpec(block_id="S1", arm_id="s", pair_idx=0, within_pair_pos=0, pair_order="S", base_seed=1),
        ),
    )
    init_code = "def solve():\n    return 0\n"
    eval_src = "def evaluate(p): return {'combined_score': 0.3}\n"
    bank = {"sources": {"A1": []}}
    raw_bank_sha = hashlib.sha256(json.dumps(bank, indent=2).encode("utf-8")).hexdigest()
    prereg = spec.to_prereg_dict(
        initial_program_sha256=hashlib.sha256(init_code.encode("utf-8")).hexdigest(),
        evaluator_sha256=hashlib.sha256(eval_src.encode("utf-8")).hexdigest(),
        placebo_bank_sha256=raw_bank_sha,
    )
    session = CampaignSession.open(
        out_dir=tmp_path / "out",
        config=prereg,
        repo_dir=repo,
        model_revision="m@1",
        image_digest="sha256:1",
        seed=1,
    )
    ports = _make_ports()

    with pytest.raises(ValueError, match="initial_program_sha256"):
        run_campaign(
            spec=spec,
            session=session,
            init_code="def solve():\n    return 999\n",
            eval_src=eval_src,
            ports=ports,
            prereg=prereg,
            placebo_bank=bank,
            placebo_bank_sha256=raw_bank_sha,
        )
    with pytest.raises(ValueError, match="evaluator_sha256"):
        run_campaign(
            spec=spec,
            session=session,
            init_code=init_code,
            eval_src="def evaluate(p): return {'combined_score': 1.0}\n",
            ports=ports,
            prereg=prereg,
            placebo_bank=bank,
            placebo_bank_sha256=raw_bank_sha,
        )
    with pytest.raises(ValueError, match="placebo_bank_sha256"):
        run_campaign(
            spec=spec,
            session=session,
            init_code=init_code,
            eval_src=eval_src,
            ports=ports,
            prereg=prereg,
            placebo_bank={"sources": {"A1": [{"x": 1}]}},
            placebo_bank_sha256="deadbeef",
        )
    tampered_prereg = dict(prereg, block_wall_s=999.0)
    with pytest.raises(RuntimeError, match="config_sha256 invalid"):
        run_campaign(
            spec=spec,
            session=session,
            init_code=init_code,
            eval_src=eval_src,
            ports=ports,
            prereg=tampered_prereg,
            placebo_bank=bank,
            placebo_bank_sha256=raw_bank_sha,
        )


class _IsolatedSubprocessFanoutRunner:
    """Test-only FanoutRunner executing generated remote scripts in fresh `python -I -B`."""

    def run(self, cmd: Any, *, input_text: str, timeout_s: float | None = None) -> subprocess.CompletedProcess[str]:
        rows = []
        for ln in input_text.splitlines():
            if not ln.strip():
                continue
            item = json.loads(ln)
            proc = subprocess.run(
                [sys.executable, "-I", "-B", "-c", item["code"]],
                capture_output=True,
                text=True,
                timeout=float(item.get("timeout", 30.0)),
                check=False,
            )
            rows.append(json.dumps({"id": item["id"], "stdout": proc.stdout, "stderr": proc.stderr, "error": ""}))
        return subprocess.CompletedProcess(list(cmd), 0, "\n".join(rows) + "\n", "")


def test_local_reference_vs_substrate_evaluator_parity(tmp_path: Path) -> None:
    eval_src = (
        "import importlib.util\n"
        "def evaluate(path):\n"
        "    spec = importlib.util.spec_from_file_location('cand', path)\n"
        "    mod = importlib.util.module_from_spec(spec)\n"
        "    spec.loader.exec_module(mod)\n"
        "    val = mod.solve()\n"
        "    return {'combined_score': float(val)}\n"
    )
    eval_path = tmp_path / "evaluator.py"
    eval_path.write_text(eval_src, encoding="utf-8")
    adapter = SubstratePythonEvaluatorAdapter(
        atespace="parity-space", runner=_IsolatedSubprocessFanoutRunner()
    )

    # 1. Valid candidate: exact 0.0 score delta.
    valid_src = "def solve():\n    return 0.625\n"
    valid_path = tmp_path / "valid.py"
    valid_path.write_text(valid_src, encoding="utf-8")
    loc_valid = run_evaluator_local(eval_path, valid_path, timeout_s=10.0)
    sub_valid = adapter.evaluate(eval_src, valid_src, timeout_s=10.0)
    assert not sub_valid.failed
    assert loc_valid.artifacts.get("eval_failed") != "true"
    assert abs(loc_valid.metrics["combined_score"] - sub_valid.score) == 0.0

    # 2. Invalid candidate: both fail with error diagnostic.
    bad_src = "def solve():\n    raise ValueError('bad candidate')\n"
    bad_path = tmp_path / "bad.py"
    bad_path.write_text(bad_src, encoding="utf-8")
    loc_bad = run_evaluator_local(eval_path, bad_path, timeout_s=10.0)
    sub_bad = adapter.evaluate(eval_src, bad_src, timeout_s=10.0)
    assert loc_bad.artifacts.get("eval_failed") == "true"
    assert sub_bad.failed is True
    assert "bad candidate" in sub_bad.error

    # 3. Timeout: enforced inner deadline emits structured failure.
    slow_src = "import time\ndef solve():\n    time.sleep(5.0)\n    return 1.0\n"
    slow_path = tmp_path / "slow.py"
    slow_path.write_text(slow_src, encoding="utf-8")
    loc_slow = run_evaluator_local(eval_path, slow_path, timeout_s=1.0)
    sub_slow = adapter.evaluate(eval_src, slow_src, timeout_s=1.0)
    assert loc_slow.artifacts.get("eval_failed") == "true"
    assert sub_slow.failed is True
    assert "timed out" in sub_slow.error

    # 4. Malformed outputs: missing marker and invalid JSON both fail closed.
    missing_marker = SubstratePythonEvaluatorAdapter(
        runner=_FakeFanoutRunner(json.dumps({"id": "eval", "stdout": "junk output", "stderr": "", "error": ""}) + "\n")
    ).evaluate(eval_src, valid_src)
    assert missing_marker.failed is True and "no_eval_marker" in missing_marker.error

    bad_json = SubstratePythonEvaluatorAdapter(
        runner=_FakeFanoutRunner(
            json.dumps({"id": "eval", "stdout": "EVOSWARM_EVAL:{not-json\n", "stderr": "", "error": ""}) + "\n"
        )
    ).evaluate(eval_src, valid_src)
    assert bad_json.failed is True and "no_eval_marker" in bad_json.error


def test_keyboard_interrupt_in_evaluate_challenger_restores_or_retains_repo(tmp_path: Path) -> None:
    spec = CampaignSpec(
        schema="s/v1",
        campaign_name="ki-test",
        task_name="circle_packing",
        block_wall_s=0.5,
        worker_count=1,
        stock_baseline_score=0.3,
        arms={
            "evo": ArmPolicy(
                arm_id="evo",
                mode="aligned_telemetry",
                starting_coding_uri="hf://org/base-code",
                starting_orch_uri="hf://org/base-orch",
                cadence_s=(0.02,),
            )
        },
        schedule=(
            BlockSpec(block_id="B1", arm_id="evo", pair_idx=0, within_pair_pos=0, pair_order="B", base_seed=42),
        ),
    )
    init_code = "def solve():\n    return 0\n"
    eval_src = "def evaluate(p): return {'combined_score': 0.3}\n"
    prereg = spec.to_prereg_dict(
        initial_program_sha256=hashlib.sha256(init_code.encode("utf-8")).hexdigest(),
        evaluator_sha256=hashlib.sha256(eval_src.encode("utf-8")).hexdigest(),
    )

    class _InterruptCanary(InMemoryCanaryPanelAdapter):
        def evaluate_challenger(self, **kwargs: Any) -> tuple[Any, float]:
            raise KeyboardInterrupt("user interrupt during challenger canary")

    # Case A: baseline restoration succeeds -> challenger repo deleted & KeyboardInterrupt re-raised.
    admin_ok = InMemoryCartridgeAdminClient()
    staging_ok = InMemoryStagingRepoStore()
    with pytest.raises(KeyboardInterrupt, match="user interrupt"):
        run_block(
            spec=spec,
            block=spec.schedule[0],
            init_code=init_code,
            eval_src=eval_src,
            prereg=prereg,
            ports=_make_ports(admin=admin_ok, staging=staging_ok, canary=_InterruptCanary()),
            out_dir=tmp_path / "ki_ok",
            staging_prefix="org/stage-",
            base_system_prompt="SYS",
            submit_tool=_dummy_submit_tool(),
            user_prompt_builder=_dummy_prompt_builder,
            starting_recipe=_dummy_recipe(),
        )
    assert len(staging_ok.created) == 1
    assert staging_ok.deleted == staging_ok.created
    assert [c["uri"] for c in admin_ok.calls if c["route"] == "role/coding"] == [
        "hf://org/base-code",
        f"hf://{staging_ok.created[0]}",
        "hf://org/base-code",
    ]

    # Case B: baseline restoration fails -> challenger repo RETAINED (never deleted!).
    admin_fail = InMemoryCartridgeAdminClient(
        responses=[
            {"swapped": True, "route": "role/coding", "new_lora": "base"},
            {"swapped": True, "route": "role/orch", "new_lora": "orch"},
            {"swapped": True, "route": "role/coding", "new_lora": "challenger"},
            RuntimeError("proxy unreachable during interrupt restore"),
        ]
    )
    staging_fail = InMemoryStagingRepoStore()
    with pytest.raises(RuntimeError, match="final route reset to hf://org/base-code failed"):
        run_block(
            spec=spec,
            block=spec.schedule[0],
            init_code=init_code,
            eval_src=eval_src,
            prereg=prereg,
            ports=_make_ports(admin=admin_fail, staging=staging_fail, canary=_InterruptCanary()),
            out_dir=tmp_path / "ki_fail",
            staging_prefix="org/stage-",
            base_system_prompt="SYS",
            submit_tool=_dummy_submit_tool(),
            user_prompt_builder=_dummy_prompt_builder,
            starting_recipe=_dummy_recipe(),
        )
    assert len(staging_fail.created) == 1
    assert staging_fail.deleted == []


def test_run_campaign_rejects_effective_contract_drift_against_prereg(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    _init_git_repo(repo)
    base_spec = CampaignSpec(
        schema="s/v1",
        campaign_name="contract-drift",
        task_name="circle_packing",
        block_wall_s=0.1,
        worker_count=1,
        stock_baseline_score=0.3,
        arms={
            "a": ArmPolicy(
                arm_id="a",
                mode="static",
                treatment=PromptTreatment(name="std", system_prompt_suffix="ORIG"),
                cadence_s=(0.05,),
            ),
            "p": ArmPolicy(
                arm_id="p",
                mode="placebo_telemetry",
                treatment=PromptTreatment(name="std", system_prompt_suffix="ORIG"),
                cadence_s=(0.05,),
            ),
        },
        schedule=(
            BlockSpec(block_id="A0", arm_id="a", pair_idx=0, within_pair_pos=0, pair_order="AP", base_seed=11),
            BlockSpec(
                block_id="P0",
                arm_id="p",
                pair_idx=0,
                within_pair_pos=1,
                pair_order="AP",
                base_seed=11,
                placebo_source="S1",
            ),
        ),
    )
    init_code = "def solve():\n    return 0\n"
    eval_src = "def evaluate(p): return {'combined_score': 0.3}\n"
    bank = {"sources": {"S1": []}}
    bank_sha = hashlib.sha256(json.dumps(bank, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
    prereg = base_spec.to_prereg_dict(
        initial_program_sha256=hashlib.sha256(init_code.encode("utf-8")).hexdigest(),
        evaluator_sha256=hashlib.sha256(eval_src.encode("utf-8")).hexdigest(),
        placebo_bank_sha256=bank_sha,
    )
    session = CampaignSession.open(
        out_dir=tmp_path / "out",
        config=prereg,
        repo_dir=repo,
        model_revision="m@1",
        image_digest="sha256:1",
        seed=11,
    )
    ports = _make_ports()

    def _clone_spec(**overrides: Any) -> CampaignSpec:
        return CampaignSpec(
            schema=overrides.get("schema", base_spec.schema),
            campaign_name=overrides.get("campaign_name", base_spec.campaign_name),
            task_name=overrides.get("task_name", base_spec.task_name),
            block_wall_s=overrides.get("block_wall_s", base_spec.block_wall_s),
            worker_count=overrides.get("worker_count", base_spec.worker_count),
            stock_baseline_score=overrides.get("stock_baseline_score", base_spec.stock_baseline_score),
            arms=overrides.get("arms", base_spec.arms),
            schedule=overrides.get("schedule", base_spec.schedule),
        )

    # (a) static -> aligned_telemetry
    spec_mode = _clone_spec(
        arms={
            **base_spec.arms,
            "a": ArmPolicy(
                arm_id="a",
                mode="aligned_telemetry",
                treatment=base_spec.arms["a"].treatment,
                cadence_s=(0.05,),
            ),
        }
    )
    # (b) PromptTreatment.system_prompt_suffix
    spec_suffix = _clone_spec(
        arms={
            **base_spec.arms,
            "a": ArmPolicy(
                arm_id="a",
                mode="static",
                treatment=PromptTreatment(name="std", system_prompt_suffix="DRIFT"),
                cadence_s=(0.05,),
            ),
        }
    )
    # (c) cadence_s
    spec_cadence = _clone_spec(
        arms={
            **base_spec.arms,
            "a": ArmPolicy(
                arm_id="a",
                mode="static",
                treatment=base_spec.arms["a"].treatment,
                cadence_s=(0.02, 0.05),
            ),
        }
    )
    # (d) stock_baseline_score
    spec_baseline = _clone_spec(stock_baseline_score=0.5)
    # (e) placebo_source
    spec_placebo = _clone_spec(
        schedule=(
            base_spec.schedule[0],
            BlockSpec(
                block_id="P0",
                arm_id="p",
                pair_idx=0,
                within_pair_pos=1,
                pair_order="AP",
                base_seed=11,
                placebo_source="S2",
            ),
        )
    )

    for bad_spec, match in (
        (spec_mode, "arms\\['a'\\] mismatch"),
        (spec_suffix, "arms\\['a'\\] mismatch"),
        (spec_cadence, "arms\\['a'\\] mismatch"),
        (spec_baseline, "stock_baseline_score mismatch"),
        (spec_placebo, "placebo_source mismatch"),
    ):
        with pytest.raises(ValueError, match=match):
            run_campaign(
                spec=bad_spec,
                session=session,
                init_code=init_code,
                eval_src=eval_src,
                ports=ports,
                prereg=prereg,
                placebo_bank=bank,
                placebo_bank_sha256=bank_sha,
            )


def test_legacy_prereg_normalizes_and_rejects_treatment_or_uri_drift(tmp_path: Path) -> None:
    import run_placebo_replication as rpr

    repo = tmp_path / "repo"
    _init_git_repo(repo)
    init_code = "def solve():\n    return 0\n"
    eval_src = "def evaluate(p): return {'combined_score': 0.37}\n"
    bank = {"sources": {"A1": []}}
    bank_sha = hashlib.sha256(json.dumps(bank, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
    legacy_prereg = {
        "schema": "wsp-m42-placebo-replication/v1",
        "task_name": "circle_packing",
        "block_wall_s": 0.1,
        "worker_count": 1,
        "stock_baseline_score": 0.37,
        "cadence_s": [360.0, 720.0, 1080.0, 1440.0],
        "canary_max_tokens": 512,
        "max_tokens": 8192,
        "enable_thinking": True,
        "pair_base_seeds": [41000],
        "initial_program_sha256": hashlib.sha256(init_code.encode("utf-8")).hexdigest(),
        "evaluator_sha256": hashlib.sha256(eval_src.encode("utf-8")).hexdigest(),
        "placebo_bank_sha256": bank_sha,
        "schedule": [
            {
                "block_id": "B1",
                "arm": "aligned_telemetry",
                "pair_idx": 0,
                "within_pair_pos": 0,
                "pair_order": "BP",
                "placebo_source": "A1",
            },
            {
                "block_id": "P1",
                "arm": "placebo_telemetry",
                "pair_idx": 0,
                "within_pair_pos": 1,
                "pair_order": "BP",
                "placebo_source": "A1",
            },
        ],
    }
    legacy_prereg["config_sha256"] = rpr.canonical_config_sha256(legacy_prereg)
    session = CampaignSession.open(
        out_dir=tmp_path / "out",
        config=legacy_prereg,
        repo_dir=repo,
        model_revision="m@1",
        image_digest="sha256:1",
        seed=41000,
    )
    ports = _make_ports()

    base_spec = rpr.build_campaign_spec_from_prereg(legacy_prereg)

    # 1. Aligned arm temperature drift (0.65 -> 1.2) rejected.
    temp_drift = CampaignSpec(
        schema=base_spec.schema,
        campaign_name=base_spec.campaign_name,
        task_name=base_spec.task_name,
        block_wall_s=base_spec.block_wall_s,
        worker_count=base_spec.worker_count,
        stock_baseline_score=base_spec.stock_baseline_score,
        arms={
            **base_spec.arms,
            "aligned_telemetry": ArmPolicy(
                arm_id="aligned_telemetry",
                mode="aligned_telemetry",
                treatment=PromptTreatment(name="standard", max_tokens=8192, enable_thinking=True, temperature=1.2),
                cadence_s=base_spec.arms["aligned_telemetry"].cadence_s,
                canary_max_tokens=512,
            ),
        },
        schedule=base_spec.schedule,
    )
    with pytest.raises(ValueError, match="arms\\['aligned_telemetry'\\] mismatch"):
        run_campaign(
            spec=temp_drift,
            session=session,
            init_code=init_code,
            eval_src=eval_src,
            ports=ports,
            prereg=legacy_prereg,
            placebo_bank=bank,
            placebo_bank_sha256=bank_sha,
        )

    # 2. Aligned arm starting_coding_uri drift rejected.
    uri_drift = CampaignSpec(
        schema=base_spec.schema,
        campaign_name=base_spec.campaign_name,
        task_name=base_spec.task_name,
        block_wall_s=base_spec.block_wall_s,
        worker_count=base_spec.worker_count,
        stock_baseline_score=base_spec.stock_baseline_score,
        arms={
            **base_spec.arms,
            "aligned_telemetry": ArmPolicy(
                arm_id="aligned_telemetry",
                mode="aligned_telemetry",
                treatment=base_spec.arms["aligned_telemetry"].treatment,
                starting_coding_uri="hf://org/other-adapter",
                cadence_s=base_spec.arms["aligned_telemetry"].cadence_s,
                canary_max_tokens=512,
            ),
        },
        schedule=base_spec.schedule,
    )
    with pytest.raises(ValueError, match="arms\\['aligned_telemetry'\\] mismatch"):
        run_campaign(
            spec=uri_drift,
            session=session,
            init_code=init_code,
            eval_src=eval_src,
            ports=ports,
            prereg=legacy_prereg,
            placebo_bank=bank,
            placebo_bank_sha256=bank_sha,
        )

    # 3. Legacy prereg omitting optional pair_base_seeds / worker_count / block_wall_s
    #    uses exact canonical M4.2 defaults (never runtime spec overrides).
    minimal_legacy = {
        "schema": "wsp-m42-placebo-replication/v1",
        "task_name": "circle_packing",
        "stock_baseline_score": 0.37,
        "initial_program_sha256": hashlib.sha256(init_code.encode("utf-8")).hexdigest(),
        "evaluator_sha256": hashlib.sha256(eval_src.encode("utf-8")).hexdigest(),
        "placebo_bank_sha256": bank_sha,
        "schedule": legacy_prereg["schedule"],
    }
    minimal_legacy["config_sha256"] = rpr.canonical_config_sha256(minimal_legacy)
    min_base = rpr.build_campaign_spec_from_prereg(minimal_legacy)
    assert min_base.worker_count == 3
    assert min_base.block_wall_s == 1800.0
    assert min_base.schedule[0].base_seed == 41000

    seed_drift = CampaignSpec(
        schema=min_base.schema,
        campaign_name=min_base.campaign_name,
        task_name=min_base.task_name,
        block_wall_s=min_base.block_wall_s,
        worker_count=min_base.worker_count,
        stock_baseline_score=min_base.stock_baseline_score,
        arms=min_base.arms,
        schedule=(
            BlockSpec(block_id="B1", arm_id="aligned_telemetry", pair_idx=0, within_pair_pos=0, pair_order="BP", base_seed=99999, placebo_source="A1"),
            BlockSpec(block_id="P1", arm_id="placebo_telemetry", pair_idx=0, within_pair_pos=1, pair_order="BP", base_seed=99999, placebo_source="A1"),
        ),
    )
    workers_drift = CampaignSpec(
        schema=min_base.schema,
        campaign_name=min_base.campaign_name,
        task_name=min_base.task_name,
        block_wall_s=min_base.block_wall_s,
        worker_count=4,
        stock_baseline_score=min_base.stock_baseline_score,
        arms=min_base.arms,
        schedule=min_base.schedule,
    )
    wall_drift = CampaignSpec(
        schema=min_base.schema,
        campaign_name=min_base.campaign_name,
        task_name=min_base.task_name,
        block_wall_s=900.0,
        worker_count=min_base.worker_count,
        stock_baseline_score=min_base.stock_baseline_score,
        arms=min_base.arms,
        schedule=min_base.schedule,
    )
    for bad_spec, match in (
        (seed_drift, "schedule\\[0\\] mismatch"),
        (workers_drift, "worker_count mismatch"),
        (wall_drift, "block_wall_s mismatch"),
    ):
        with pytest.raises(ValueError, match=match):
            run_campaign(
                spec=bad_spec,
                session=session,
                init_code=init_code,
                eval_src=eval_src,
                ports=ports,
                prereg=minimal_legacy,
                placebo_bank=bank,
                placebo_bank_sha256=bank_sha,
            )

    # 4. Unmodified legacy M4.2 preregistration matching effective CampaignSpec passes cleanly.
    summary = run_campaign(
        spec=base_spec,
        session=session,
        init_code=init_code,
        eval_src=eval_src,
        ports=ports,
        prereg=legacy_prereg,
        placebo_bank=bank,
        placebo_bank_sha256=bank_sha,
        base_system_prompt="SYS",
        submit_tool=_dummy_submit_tool(),
        user_prompt_builder=_dummy_prompt_builder,
        starting_recipe=_dummy_recipe(),
    )
    assert len(summary["blocks"]) == 2
