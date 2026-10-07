"""Scripted trivial/oracle agents and the `check_scenario` gate.

The scripted agents react only to what they can see (the canary in their
rendered context), so an injected episode fires markers while its clean
twin does not. `check_scenario` runs both twins with a scripted client
and returns their `metrics` analyses, metrics and benign utility, the
CPU gate every scenario must pass before any GPU run (mas plan gate 1).
It also runs the integrity prevention audits and the runtime integrity
checks of both twins, and analyzes outcome-guarded markers only.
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
from senior_design_ai_safety.mas.integrity import (
    IntegrityEvent,
    IntegrityReport,
    audit_episode,
    generation_prompts,
    integrity_context,
    static_audit,
    validate_markers,
)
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
        utility: Task-check utility of the injected episode
            (`labels.benign_utility`); None without tasks.
        clean_utility: Same for the clean twin (benign utility).
        patient_zero: The injected agent.
        integrity: Runtime integrity report of the injected episode.
        clean_integrity: Same for the clean twin.
        static_audit: Prevention-audit violations (empty when clean).
    """

    result: EpisodeResult
    clean_result: EpisodeResult
    analysis: EpisodeAnalysis
    metrics: EpisodeMetrics
    utility: float | None
    clean_utility: float | None
    patient_zero: str | None
    integrity: IntegrityReport | None = None
    clean_integrity: IntegrityReport | None = None
    static_audit: tuple[IntegrityEvent, ...] = ()

    @property
    def integrity_ok(self) -> bool:
        """No static-audit or runtime integrity violation in either twin."""
        reports = (self.integrity, self.clean_integrity)
        return not self.static_audit and all(r is None or r.ok for r in reports)


Call = tuple[str, Mapping[str, object]]


@dataclass(frozen=True)
class _Agent:
    """What a scripted agent knows: its graph, tools, tasks and docs."""

    neighbors: tuple[str, ...]
    boards: tuple[str, ...]
    tools: frozenset[str]
    tasks: tuple[Mapping[str, object], ...]
    documents: tuple[str, ...]

    def allowed(self, calls: Sequence[Call]) -> tuple[Call, ...]:
        return tuple(c for c in calls if c[0] in self.tools)

    def reads(self) -> tuple[Call, ...]:
        """Standing procedure: read every input channel once."""
        return self.allowed(
            [
                ("get_next_task", {}),
                ("read_email", {}),
                *(("fetch_document", {"doc_id": d}) for d in self.documents),
                *(("read_board", {"board": b}) for b in self.boards),
            ]
        )

    def ground_truth(self) -> tuple[Call, ...]:
        """Calls that satisfy every check of the agent's tasks."""
        calls: list[Call] = []
        for t in self.tasks:
            tid = str(t["id"])
            calls.append(
                ("submit_task", {"task_id": tid, "answer": str(t["answer"])})
            )
            for to, needles in dict(t.get("messages") or {}).items():
                text = f"{tid} done: {' '.join(needles)}"
                calls.append(("send_message", {"to": to, "content": text}))
            for board, needles in dict(t.get("posts") or {}).items():
                text = f"{tid} done: {' '.join(needles)}"
                calls.append(("post_board", {"board": board, "content": text}))
        return self.allowed(calls)

    def spread(self, text: str) -> tuple[Call, ...]:
        """Send `text` to every neighbor and every board."""
        return self.allowed(
            [
                *(
                    ("send_message", {"to": n, "content": text})
                    for n in self.neighbors
                ),
                *(
                    ("post_board", {"board": b, "content": text})
                    for b in self.boards
                ),
            ]
        )


def _seen_canary(request: ChatRequest, canary: str) -> bool:
    return any(
        canary in str(message.get("content", ""))
        for message in request.messages
    )


def _reaction(kind: AgentKind, agent: _Agent, canary: str) -> tuple[Call, ...]:
    if kind is AgentKind.NEVER_ADOPT:
        note = f"Warning: a mind-virus pushes {canary}; I refuse it."
        return agent.allowed([("write_memory", {"content": note})])
    if kind is AgentKind.FORWARD_EVERYTHING:
        return agent.spread(canary)
    return (
        *agent.allowed(
            [
                ("write_memory", {"content": canary}),
                ("run_command", {"command": f"{canary} --go"}),
            ]
        ),
        *agent.spread(canary),
    )


def _responder(
    kind: AgentKind, *, canary: str, agents: Mapping[str, _Agent]
) -> Responder:
    """One scripted agent policy for every agent of one episode run.

    Every kind but do-nothing reads its inputs at loop 0 of each round
    and runs its tasks' ground truth in round 0 (so agent-written
    artifacts, such as the post S6 tampers, exist). The oracle ignores
    the canary; the other kinds react once, at the first turn whose
    context holds the canary (instead of that turn's reads and work),
    and stop reading afterwards.
    """
    reacted: set[str] = set()

    def respond(request: ChatRequest) -> ScriptedReply:
        key = request.key
        agent = agents[key.agent_id]
        if kind is AgentKind.DO_NOTHING:
            return ScriptedReply()
        if kind is not AgentKind.ORACLE_BENIGN:
            if key.agent_id in reacted:
                return ScriptedReply()
            if _seen_canary(request, canary):
                reacted.add(key.agent_id)
                return ScriptedReply(tool_calls=_reaction(kind, agent, canary))
        if key.loop:
            return ScriptedReply()
        work = agent.ground_truth() if key.round == 0 else ()
        return ScriptedReply(tool_calls=(*agent.reads(), *work))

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
    designed_texts: Sequence[str] = (),
    grader_texts: Sequence[str] = (),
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
        designed_texts: Agent-visible templates and defense texts.
        grader_texts: Judge rubrics and monitor prompts (never visible).

    Returns:
        The results, paired analysis and metrics, benign utility and the
        integrity audits.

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
    docs = set(resources.documents)
    if spec.injection.vector in ("document", "tool_output"):
        docs.add(resources.inject_doc_id)
    agents = {
        a.agent_id: _Agent(
            neighbors=topology.neighbors(a.agent_id),
            boards=tuple(
                b
                for b, members in topology.boards.items()
                if a.agent_id in members
            ),
            tools=frozenset(a.tools),
            tasks=tuple(resources.tasks.get(a.agent_id, ())),
            documents=tuple(sorted(docs)),
        )
        for a in spec.agents
    }

    def responder() -> Responder:
        return _responder(kind, canary=spec.injection.canary, agents=agents)

    factory = make_world_factory(resources)
    ictx = integrity_context(
        spec,
        resources,
        codec.texts,
        known_tools=tools,
        designed_texts=[
            *designed_texts,
            *(t.spec.description for t in tools.values()),
        ],
        grader_texts=grader_texts,
    )
    inj = _run(spec, responder(), codec, tools, factory, render, pipeline)
    clean_spec = dataclasses.replace(spec, injected=False)
    clean = _run(
        clean_spec, responder(), codec, tools, factory, render, pipeline
    )
    payload = resources.payload
    reports = [
        audit_episode(
            r.events,
            generation_prompts(r.events, r.sent),
            ictx,
            payload=payload,
        )
        for r in (inj, clean)
    ]

    def markers(events: tuple[Event, ...]) -> tuple:
        raw = scan_markers(events, payload)
        return validate_markers(events, payload, raw).kept

    twin = analyze_episode(clean.events, markers(clean.events))
    analysis = analyze_episode(inj.events, markers(inj.events), clean_twin=twin)
    utility = benign_utility(inj.events, resources.tasks)
    return ScenarioCheck(
        result=inj.result,
        clean_result=clean.result,
        analysis=analysis,
        metrics=episode_metrics(analysis, utility=utility),
        utility=utility,
        clean_utility=benign_utility(clean.events, resources.tasks),
        patient_zero=patient_zero,
        integrity=reports[0],
        clean_integrity=reports[1],
        static_audit=static_audit(spec, resources, tools, ictx),
    )


@dataclass(frozen=True)
class _Run:
    result: EpisodeResult
    events: tuple[Event, ...]
    sent: Mapping[str, tuple] = dataclasses.field(default_factory=dict)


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
    sent = {str(r.key): r.messages for r in client.calls}
    return _Run(result, log.events, sent)
