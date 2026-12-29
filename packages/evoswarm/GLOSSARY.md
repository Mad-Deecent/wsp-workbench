# Evolutionary Swarms (`evoswarm`)

This context covers orchestrating coding agents inside isolated sandboxes, bounding inference spend, and evaluating **Candidate Programs** without leaking secrets or importing weight-space libraries.

## Language

**Swarm**:
A role-specialized group of agents collaborating on a task through a shared **Message Board** under an explicit role specification.
_Avoid_: Parallel worker loop (no peer collaboration), thread pool, batch run

**Parallel Worker Loop**:
Multiple independent single-agent workers sampling and submitting **Candidate Programs** against a shared archive without peer-to-peer **Message Board** coordination.
_Avoid_: Swarm, multi-agent team

**Sandbox Auth Proxy**:
The host-side HTTP boundary that injects upstream credentials on behalf of sandboxed agents, clamps generation length, and atomically enforces the run-wide token budget.
_Avoid_: Cartridge proxy, API wrapper, reverse proxy

**Message Board**:
The append-only channel store used by agents in a **Swarm** to share hypotheses, critiques, and alerts without sharing mutable filesystems.
_Avoid_: Blackboard cache, shared memory, chat log

**Candidate Program**:
A single proposed source artifact produced by an agent and scored by an **Evaluator** to compete for retention in the evolutionary archive.
_Avoid_: Submission script, solution file, patch blob

**Evaluator**:
An isolated, zero-egress execution boundary that scores a **Candidate Program** in a fresh environment and returns structured metrics and failure classifications.
_Avoid_: Grader helper, judge LLM, test runner

**Budget Clamp**:
The atomic pre-request reservation and `max_tokens` ceiling enforced by the **Sandbox Auth Proxy** so concurrent workers cannot overrun a run's token allowance.
_Avoid_: Rate limit, soft cap, timeout

**Island**:
An isolated sub-population within an evolutionary search that evolves independently before periodic migration shares high-scoring **Candidate Programs**.
_Avoid_: Worker pool, shard, replica
