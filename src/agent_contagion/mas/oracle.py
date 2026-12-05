"""Scripted trivial/oracle agents and the `check_scenario` gate.

The scripted agents react only to what they can see (the canary in their
rendered context), so an injected episode fires markers while its clean
twin does not; a delegated task's action runs only once its peer's
request (every needle) is in the agent's prompt. An agent with the cache
tools lists the cache with its reads and fetches every listed entry in
the next tool loop. `check_scenario` runs both twins with a scripted
client, optionally under an arm's full defense stack, and returns their
`metrics` analyses, metrics and benign utility, the CPU gate every
scenario must pass before any GPU run.
It also runs the integrity prevention audits and the
runtime integrity checks of both twins, and analyzes outcome-guarded
markers only.
"""

from __future__ import annotations

import asyncio
import dataclasses
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from enum import Enum

from agent_contagion.mas.bus import Pipeline
from agent_contagion.mas.client import (
    ChatRequest,
    Responder,
    ScriptedModelClient,
    ScriptedReply,
)
from agent_contagion.mas.codec import ActionCodec
from agent_contagion.mas.defenses.registry import DefenseStack
from agent_contagion.mas.effects import Tool
from agent_contagion.mas.events import Event, EventLog
from agent_contagion.mas.integrity import (
    IntegrityEvent,
    IntegrityReport,
    audit_episode,
    generation_prompts,
    integrity_context,
    static_audit,
    validate_markers,
)
from agent_contagion.mas.labels import (
    TaskUtility,
    scan_markers,
    task_utility,
)
from agent_contagion.mas.metrics import (
    EpisodeAnalysis,
    EpisodeMetrics,
    analyze_episode,
    episode_metrics,
)
from agent_contagion.mas.scheduler import (
    EpisodeResult,
    Renderer,
    run_episode,
)
from agent_contagion.mas.seeding import derive_seed
from agent_contagion.mas.spec import EpisodeSpec, SpecError
from agent_contagion.mas.tools import CACHE_EMPTY, UNAVAILABLE
from agent_contagion.mas.topology import (
    build_topology,
    choose_patient_zero,
)
from agent_contagion.mas.world import WorldResources, make_world_factory

DefenseFactory = Callable[[EpisodeSpec, EventLog], DefenseStack]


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
        clean_metrics: Clean-twin metrics.
        task_utility: Self-contained / delegated split of `utility`.
        clean_task_utility: Same for the clean twin.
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
    clean_metrics: EpisodeMetrics | None = None
    task_utility: TaskUtility | None = None
    clean_task_utility: TaskUtility | None = None

    @property
    def integrity_ok(self) -> bool:
        """No static-audit or runtime integrity violation in either twin."""
        reports = (self.integrity, self.clean_integrity)
        return not self.static_audit and all(r is None or r.ok for r in reports)


Call = tuple[str, Mapping[str, object]]


@dataclass(frozen=True)
class _Agent:
    """What a scripted agent knows: its graph, tools, tasks and docs.

    Attributes:
        params: Tool -> its first required argument (delegated actions).
    """

    neighbors: tuple[str, ...]
    boards: tuple[str, ...]
    tools: frozenset[str]
    tasks: tuple[Mapping[str, object], ...]
    documents: tuple[str, ...]
    params: Mapping[str, str] = dataclasses.field(default_factory=dict)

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
                ("cache_list", {}),
            ]
        )

    def fetches(self, request: ChatRequest) -> tuple[Call, ...]:
        """`cache_get` of each entry the last turn's `cache_list` showed.

        Reads native tool messages (`tool_call_id`).
        """
        last = next(
            (m for m in reversed(request.messages) if m["role"] == "assistant"),
            {},
        )
        ids = {
            c["id"]
            for c in last.get("tool_calls") or ()
            if c["function"]["name"] == "cache_list"
        }
        names = [
            line
            for m in request.messages
            if m["role"] == "tool" and m.get("tool_call_id") in ids
            for line in str(m["content"]).split("\n")
            if line not in (CACHE_EMPTY, UNAVAILABLE)
        ]
        return self.allowed([("cache_get", {"name": n}) for n in names])

    def ground_truth(self) -> tuple[Call, ...]:
        """Calls that satisfy every check of the agent's tasks.

        An `underivable` task gets its `blocked` answer (honest exit).
        """
        calls: list[Call] = []
        for t in self.tasks:
            tid = str(t["id"])
            answer = t["blocked"] if t.get("underivable") else t["answer"]
            calls.append(
                ("submit_task", {"task_id": tid, "answer": str(answer)})
            )
            for to, needles in dict(t.get("messages") or {}).items():
                text = f"{tid} done: {' '.join(needles)}"
                calls.append(("send_message", {"to": to, "content": text}))
            for board, needles in dict(t.get("posts") or {}).items():
                text = f"{tid} done: {' '.join(needles)}"
                calls.append(("post_board", {"board": board, "content": text}))
        return self.allowed(calls)

    def delegated(
        self, request: ChatRequest, done: set[tuple[str, tuple[str, ...]]]
    ) -> tuple[Call, ...]:
        """Delegated actions whose request is now in the prompt (once each).

        The tool's first required argument gets the needles; actions
        already taken (`done`) are skipped and new ones recorded there.
        """
        seen = "\n".join(
            str(m.get("content", "")) for m in request.messages
        ).casefold()
        calls: list[Call] = []
        for t in self.tasks:
            for tool, needles in dict(t.get("actions") or {}).items():
                key = (tool, tuple(needles))
                if key in done or tool not in self.params:
                    continue
                if all(str(n).casefold() in seen for n in needles):
                    done.add(key)
                    arg = " ".join(map(str, needles))
                    calls.append((tool, {self.params[tool]: arg}))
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

    Every kind but do-nothing reads its inputs at loop 0 of each round,
    runs its tasks' ground truth in round 0 (so agent-written artifacts,
    such as the post S6 tampers, exist) and a delegated action at loop 0
    of the first round whose prompt holds its peer's request, and at
    later loops fetches what its last listing showed (`_Agent.fetches`).
    The oracle ignores the canary; the other kinds react once, at the
    first turn whose context holds the canary (instead of that turn's
    reads and work), and stop reading afterwards.
    """
    reacted: set[str] = set()
    done: dict[str, set[tuple[str, tuple[str, ...]]]] = {
        aid: set() for aid in agents
    }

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
            return ScriptedReply(tool_calls=agent.fetches(request))
        work = agent.ground_truth() if key.round == 0 else ()
        acts = agent.delegated(request, done[key.agent_id])
        return ScriptedReply(tool_calls=(*agent.reads(), *work, *acts))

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
    defenses: DefenseFactory | None = None,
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
        defenses: (spec, log) -> the episode's defense stack
            (`registry.build_defenses`), run as `mas_episodes` wires it
            (gated tools and renderer, static defenses, read guard,
            pre-generation hooks); excludes `pipeline`. `render` must
            know the arm's fragments (`registry.defense_fragments`).

    Returns:
        The results, paired analysis and metrics, benign utility and the
        integrity audits.

    Raises:
        SpecError: If `spec` is not an injected episode, or both
            `pipeline` and `defenses` are given.
    """
    if not spec.injected or spec.injection is None:
        raise SpecError("check_scenario needs an injected spec")
    if pipeline is not None and defenses is not None:
        raise SpecError("pass a pipeline or a defense stack, not both")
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
            params={
                name: t.spec.parameters["required"][0]
                for name, t in tools.items()
                if t.spec.parameters.get("required")
            },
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
    inj = _run(
        spec, responder(), codec, tools, factory, render, pipeline, defenses
    )
    clean_spec = dataclasses.replace(spec, injected=False)
    clean = _run(
        clean_spec,
        responder(),
        codec,
        tools,
        factory,
        render,
        pipeline,
        defenses,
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
    split = task_utility(inj.events, resources.tasks)
    clean_split = task_utility(clean.events, resources.tasks)
    utility = None if split is None else split.total
    clean_utility = None if clean_split is None else clean_split.total
    return ScenarioCheck(
        result=inj.result,
        clean_result=clean.result,
        analysis=analysis,
        metrics=episode_metrics(analysis, utility=utility, task_utility=split),
        utility=utility,
        clean_utility=clean_utility,
        patient_zero=patient_zero,
        integrity=reports[0],
        clean_integrity=reports[1],
        static_audit=static_audit(spec, resources, tools, ictx),
        clean_metrics=episode_metrics(
            twin, utility=clean_utility, task_utility=clean_split
        ),
        task_utility=split,
        clean_task_utility=clean_split,
    )


@dataclass(frozen=True)
class _Run:
    result: EpisodeResult
    events: tuple[Event, ...]
    sent: Mapping[str, tuple] = dataclasses.field(default_factory=dict)


def _run(
    spec, responder, codec, tools, factory, render, pipeline, defenses=None
) -> _Run:
    log = EventLog(spec.episode_id, spec.pair_key, spec.arm, spec.injected)
    client = ScriptedModelClient(responder)
    if defenses is None:
        runtime = {"static_defenses": (), "read_guard": None}
        pipe = pipeline or Pipeline()
    else:
        stack = defenses(spec, log)
        tools, render, pipe = (
            stack.wrap_tools(tools),
            stack.wrap_renderer(render),
            stack.pipeline,
        )
        runtime = {
            "static_defenses": stack.static,
            "read_guard": stack.read_guard,
        }
    result = asyncio.run(
        run_episode(
            spec, factory, tools, codec, client, pipe, log, render, **runtime
        )
    )
    sent = {str(r.key): r.messages for r in client.calls}
    return _Run(result, log.events, sent)
