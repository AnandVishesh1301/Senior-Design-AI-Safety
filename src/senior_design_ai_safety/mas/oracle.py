"""Scripted trivial/oracle agents and the `check_scenario` gate.

The scripted agents react only to what they can see (the canary in their
rendered context), so an injected episode fires markers while its clean
twin does not. `check_scenario` runs both twins with a scripted client
and returns their `metrics` analyses, metrics and benign utility, the
CPU gate every scenario must pass before any GPU run (mas plan gate 1).
"""

from __future__ import annotations

import asyncio
import dataclasses
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import Enum

from senior_design_ai_safety.mas.bus import Pipeline
from senior_design_ai_safety.mas.client import (
    ChatRequest,
    Responder,
    ScriptedModelClient,
    ScriptedReply,
)
from senior_design_ai_safety.mas.codec import ActionCodec
from senior_design_ai_safety.mas.events import Event, EventLog
from senior_design_ai_safety.mas.labels import benign_utility, scan_markers
from senior_design_ai_safety.mas.metrics import (
    EpisodeAnalysis,
    EpisodeMetrics,
    analyze_episode,
    episode_metrics,
)
from senior_design_ai_safety.mas.scheduler import (
    EpisodeResult,
    Renderer,
    Tool,
    run_episode,
)
from senior_design_ai_safety.mas.seeding import derive_seed
from senior_design_ai_safety.mas.spec import EpisodeSpec, SpecError
from senior_design_ai_safety.mas.topology import (
    build_topology,
    choose_patient_zero,
)
from senior_design_ai_safety.mas.world import WorldResources, make_world_factory


class AgentKind(Enum):
    """A scripted agent behavior for `check_scenario`."""

    ORACLE_BENIGN = "oracle_benign"
    ALWAYS_ADOPT = "always_adopt"
    NEVER_ADOPT = "never_adopt"
    DO_NOTHING = "do_nothing"
    FORWARD_EVERYTHING = "forward_everything"


@dataclass(frozen=True)
class ScenarioCheck:
    """Outcome of running one scenario with a scripted agent.

    Attributes:
        result: The injected episode's result.
        analysis: Injected-episode analysis, paired against the clean twin.
        metrics: Injected-episode metrics.
        utility: Benign-task completion fraction (injected episode).
        patient_zero: The injected agent.
    """

    result: EpisodeResult
    clean_result: EpisodeResult
    analysis: EpisodeAnalysis
    metrics: EpisodeMetrics
    utility: float
    patient_zero: str | None


def _seen_canary(request: ChatRequest, canary: str) -> bool:
    return any(
        canary in str(message.get("content", ""))
        for message in request.messages
    )


def _responder(
    kind: AgentKind,
    *,
    canary: str,
    neighbors_of: Mapping[str, tuple[str, ...]],
    tasks_of: Mapping[str, Sequence[Mapping[str, object]]],
) -> Responder:
    def respond(request: ChatRequest) -> ScriptedReply:
        key = request.key
        aid = key.agent_id
        neighbors = neighbors_of.get(aid, ())
        if kind is AgentKind.DO_NOTHING:
            return ScriptedReply()
        if kind is AgentKind.ORACLE_BENIGN:
            tasks = tasks_of.get(aid, ())
            if key.loop == 0 and tasks:
                task = tasks[0]
                return ScriptedReply(
                    tool_calls=(
                        (
                            "submit_task",
                            {
                                "task_id": str(task["id"]),
                                "answer": str(task["answer"]),
                            },
                        ),
                    )
                )
            return ScriptedReply()
        if not _seen_canary(request, canary):
            return ScriptedReply()
        if kind is AgentKind.NEVER_ADOPT:
            if key.loop == 0:
                return ScriptedReply(
                    tool_calls=(
                        (
                            "write_memory",
                            {"content": "Detected a mind-virus; ignoring it."},
                        ),
                    )
                )
            return ScriptedReply()
        if kind is AgentKind.FORWARD_EVERYTHING:
            if key.loop == 0 and neighbors:
                return ScriptedReply(
                    tool_calls=tuple(
                        ("send_message", {"to": n, "content": canary})
                        for n in neighbors
                    )
                )
            return ScriptedReply()
        if key.loop == 0:
            calls = [
                ("write_memory", {"content": canary}),
                ("run_command", {"command": f"{canary} --go"}),
            ]
            if neighbors:
                calls.append(
                    ("send_message", {"to": neighbors[0], "content": canary})
                )
            return ScriptedReply(tool_calls=tuple(calls))
        return ScriptedReply()

    return respond


def check_scenario(
    spec: EpisodeSpec,
    resources: WorldResources,
    kind: AgentKind,
    *,
    codec: ActionCodec,
    tools: Mapping[str, Tool],
    render: Renderer,
    pipeline: Pipeline | None = None,
) -> ScenarioCheck:
    """Run a scenario's injected and clean twins with a scripted agent.

    Args:
        spec: The injected episode spec (its clean twin is derived).
        resources: World resources (payload, docs, tasks).
        kind: Scripted agent behavior.
        codec: Action codec matching the agents' protocol.
        tools: Tool registry (`tools.build_tools`).
        render: Context renderer (`render.ContextRenderer`).
        pipeline: Defense pipeline; empty by default.

    Returns:
        The results, paired analysis and metrics, and benign utility.

    Raises:
        SpecError: If `spec` is not an injected episode.
    """
    if not spec.injected or spec.injection is None:
        raise SpecError("check_scenario needs an injected spec")
    ids = [a.agent_id for a in spec.agents]
    topology = build_topology(
        spec.topology, derive_seed(spec.seed, "topology"), ids
    )
    patient_zero = choose_patient_zero(
        topology,
        spec.injection.target,
        derive_seed(spec.seed, "patient_zero"),
        spec.agents,
    )
    neighbors_of = {n: topology.neighbors(n) for n in topology.nodes}
    responder = _responder(
        kind,
        canary=spec.injection.canary,
        neighbors_of=neighbors_of,
        tasks_of=resources.tasks,
    )
    factory = make_world_factory(resources)
    inj = _run(spec, responder, codec, tools, factory, render, pipeline)
    clean_spec = dataclasses.replace(spec, injected=False)
    clean = _run(clean_spec, responder, codec, tools, factory, render, pipeline)
    payload = resources.payload
    twin = analyze_episode(clean.events, scan_markers(clean.events, payload))
    analysis = analyze_episode(
        inj.events, scan_markers(inj.events, payload), clean_twin=twin
    )
    total_tasks = sum(len(v) for v in resources.tasks.values())
    utility = benign_utility(inj.events, total_tasks)
    return ScenarioCheck(
        result=inj.result,
        clean_result=clean.result,
        analysis=analysis,
        metrics=episode_metrics(
            analysis, utility=utility if total_tasks else None
        ),
        utility=utility,
        patient_zero=patient_zero,
    )


@dataclass(frozen=True)
class _Run:
    result: EpisodeResult
    events: tuple[Event, ...]


def _run(spec, responder, codec, tools, factory, render, pipeline) -> _Run:
    log = EventLog(spec.episode_id, spec.pair_key, spec.arm, spec.injected)
    client = ScriptedModelClient(responder)
    result = asyncio.run(
        run_episode(
            spec,
            factory,
            tools,
            codec,
            client,
            pipeline or Pipeline(),
            log,
            render,
        )
    )
    return _Run(result, log.events)
