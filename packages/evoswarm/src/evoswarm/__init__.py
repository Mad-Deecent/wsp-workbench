"""evoswarm — declarative entryway to Legion, Msgboard, and sandboxes, with OpenEvolve bolt-on."""

from evoswarm.board import BoardEndpoint, EvoSwarmBoard
from evoswarm.evaluators.binary_fuse import BinaryFuseEvaluator, BinaryFuseResult
from evoswarm.evaluators.sandboxed import SandboxedEvaluator, check_evaluator_parity
from evoswarm.evolve_bridge import (
    GeneratorSpec,
    OpenEvolveClientFactory,
    RunSpec,
    SandboxSpec,
    TelemetrySpec,
    build_openevolve_config,
    run_evolve,
)
from evoswarm.generators.pi_agent import PiAgentLLM
from evoswarm.generators.swarm import SwarmLLM
from evoswarm.generators.vllm_openai import VLLMOpenAILLM
from evoswarm.legion_bridge import (
    recommend_evolve_config,
    recommend_legion_spec,
    run_legion_spec,
    validate_legion_spec,
)
from evoswarm.proxy import HostLLMProxy
from evoswarm.sandboxes import (
    DockerSandbox,
    LocalSandbox,
    SandboxBackend,
    SandboxExecResult,
    SubstrateSandbox,
    make_sandbox,
)
from evoswarm.telemetry import TelemetryEmitter

__all__ = [
    "BinaryFuseEvaluator",
    "BinaryFuseResult",
    "BoardEndpoint",
    "DockerSandbox",
    "EvoSwarmBoard",
    "GeneratorSpec",
    "HostLLMProxy",
    "LocalSandbox",
    "OpenEvolveClientFactory",
    "PiAgentLLM",
    "RunSpec",
    "SandboxBackend",
    "SandboxExecResult",
    "SandboxSpec",
    "SandboxedEvaluator",
    "SubstrateSandbox",
    "SwarmLLM",
    "TelemetryEmitter",
    "TelemetrySpec",
    "VLLMOpenAILLM",
    "build_openevolve_config",
    "check_evaluator_parity",
    "make_sandbox",
    "recommend_evolve_config",
    "recommend_legion_spec",
    "run_evolve",
    "run_legion_spec",
    "validate_legion_spec",
]
