#!/usr/bin/env python3
"""End-to-end offline tests for `experiments/py_campaign_runner.py` and wired callers."""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

import pytest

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
