"""Synchronous-round episode runner: snapshot -> propose -> settle.

Per round t: deliveries due at t pass `on_deliver`; the world freezes its
shared state; every active agent renders its context and generates
concurrently (one barrier per tool loop, results processed in agent-id
order, so HTTP completion order never matters); private effects apply
immediately inside the agent's tool loop; shared effects and sends commit
at round end in the settlement order; sends become visible at t + 1.
Generation seeds exclude arm and injected flag (common random numbers).
Pre-generation hooks see each request with its exact prompt token ids
(server chat template) before it is sent, in agent-id order. A tool
result that holds stored artifacts (board posts, shared documents,
emails; read effects with `ARTIFACTS_KEY`) passes the read guard (the
defense stack's content verification) before it is logged and enters
the context.
Server-parsed tool calls past the codec's per-turn limit are neither run
nor replayed; the generation event logs them (`DROPPED_CALLS_KEY`) and
any text the server dropped around parsed calls (`HIDDEN_TEXT_KEY`),
never agent-visible.
"""

from __future__ import annotations

import asyncio
import dataclasses
from collections import defaultdict
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

from agent_contagion.mas.bus import (
    BOARD_PREFIX,
    DM,
    Bus,
    Envelope,
    InboxItem,
    Pipeline,
    StaticDefense,
    apply_static_defenses,
)
from agent_contagion.mas.client import (
    ChatRequest,
    ChatResult,
    ContextLengthError,
    ModelAPIError,
    ModelClient,
    RequestKey,
    XargsBuilder,
    profile_request,
)
from agent_contagion.mas.codec import (
    Action,
    ActionCodec,
    ToolSpec,
    fill_template,
)
from agent_contagion.mas.events import (
    REQ_MAX_TOKENS,
    REQ_MODEL,
    REQ_SEED,
    REQ_TEMPERATURE,
    REQ_TOP_K,
    REQ_TOP_P,
    RESP_FINISH,
    RESP_ID,
    TOOL_ARGS,
    TOOL_CALL_ID,
    TOOL_NAME,
    USAGE_IN,
    USAGE_OUT,
    EventKind,
    EventLog,
    TokenRecord,
    token_ids_sha256,
)
from agent_contagion.mas.seeding import derive_seed
from agent_contagion.mas.spec import (
    AgentSpec,
    EpisodeSpec,
    SpecError,
)
from agent_contagion.mas.topology import (
    Topology,
    build_topology,
    choose_patient_zero,
)

EFFECT_EVENT_KINDS = (
    EventKind.MEMORY_WRITE,
    EventKind.BOARD_POST,
    EventKind.BOARD_READ,
)
DENIED_EFFECT = "authority_denied"
PEER_BLOCKS_KEY = "peer_blocks"
PRE_GENERATION_KEY = "pre_generation"
DROPPED_CALLS_KEY = "dropped_tool_calls"
HIDDEN_TEXT_KEY = "hidden_text"
ARTIFACTS_KEY = "artifacts"


@dataclass(frozen=True)
class Effect:
    """A state change returned by a tool (or applied by the runtime).

    Kind `DENIED_EFFECT` marks a privileged call refused by authority: it
    is logged with the tool result but never applied to the world.

    Attributes:
        kind: World-defined effect kind.
        shared: Commits at round end in settlement order (else at once).
        data: World-defined payload (JSON values).
        text: Content written, for content-bearing effects.
        event_kind: Event logged when applied (`memory_write`,
            `board_post`, `board_read`); None for none.
        origin_event_ids: Events of the artifacts read (lineage sources).
        conflict_key: Effects of different agents with the same key
            conflict under `reject_conflicts`.
        actor: Set by the runtime.
        source_event_id: Set by the runtime: the event that applied it.
    """

    kind: str
    shared: bool = False
    data: Mapping[str, Any] = field(default_factory=dict)
    text: str | None = None
    event_kind: EventKind | None = None
    origin_event_ids: tuple[str, ...] = ()
    conflict_key: str | None = None
    actor: str | None = None
    source_event_id: str | None = None

    def __post_init__(self) -> None:
        if self.event_kind is not None and self.event_kind not in (
            EFFECT_EVENT_KINDS
        ):
            raise ValueError(f"effect event_kind {self.event_kind}")

    def to_dict(self) -> dict[str, Any]:
        """Return the effect as JSON values."""
        out = dataclasses.asdict(self)
        out["type"] = "effect"
        return out


@dataclass(frozen=True)
class SendEffect:
    """A direct message (`dm`) or board post (`board:<id>`).

    Attributes:
        recipients: DM recipients; empty for posts (board participants
            other than the sender receive them).
        actor: Set by the runtime.
        source_event_id: Set by the runtime.
        envelope_id: Set by the runtime: the bus envelope. A board post
            with one is shown to its author and to each member once its
            delivery reaches them (store reads follow push holds/drops);
            None shows it to every member.
        sunk: Set by the runtime: a defense dropped the send at
            `on_send`. A sunk board post stays visible to its author only,
            so a sink looks like ordinary operation to the sender.
    """

    channel: str
    text: str
    recipients: tuple[str, ...] = ()
    actor: str | None = None
    source_event_id: str | None = None
    envelope_id: str | None = None
    sunk: bool = False

    def __post_init__(self) -> None:
        if self.channel == DM and not self.recipients:
            raise ValueError("a dm needs recipients")
        if self.channel.startswith(BOARD_PREFIX) and self.recipients:
            raise ValueError("board posts take recipients from the board")

    @property
    def shared(self) -> bool:
        """Always True: sends commit at round end."""
        return True

    def to_dict(self) -> dict[str, Any]:
        """Return the effect as JSON values."""
        out = dataclasses.asdict(self)
        out["type"] = "send"
        return out


ToolOutput = tuple[str, Sequence[Effect | SendEffect]]


class Tool(Protocol):
    """A simulated tool: a pure function of the agent's view."""

    spec: ToolSpec

    def __call__(
        self, view: Any, agent_id: str, args: Mapping[str, Any]
    ) -> ToolOutput:
        """Return (agent-visible result text, effects); errors as text."""


@dataclass(frozen=True)
class FunctionTool:
    """A `Tool` from a spec and a plain function."""

    spec: ToolSpec
    fn: Callable[[Any, str, Mapping[str, Any]], ToolOutput]

    def __call__(
        self, view: Any, agent_id: str, args: Mapping[str, Any]
    ) -> ToolOutput:
        """Run the function."""
        return self.fn(view, agent_id, args)


class World(Protocol):
    """Simulated world state of one episode."""

    def snapshot(self) -> None:
        """Freeze the shared state that `view` exposes this round."""

    def view(self, agent_id: str) -> Any:
        """Agent view: frozen shared state + the agent's live private state."""

    def apply_private(self, effect: Effect) -> None:
        """Apply an effect on the actor's private state."""

    def apply_shared(self, effect: Effect | SendEffect) -> None:
        """Apply a committed shared effect, accepted send or sunk post."""

    def hash(self) -> str:
        """Digest of the full state."""


WorldFactory = Callable[[EpisodeSpec, Topology], World]


@dataclass(frozen=True)
class HistoryItem:
    """One conversation message and the events it renders.

    Attributes:
        round: Round the message was added in (truncation drops whole
            rounds); None if unknown.
        text_span: [start, end) of the delivered text in the content of
            a one-delivery peer block; None otherwise.
    """

    event_ids: tuple[str, ...]
    message: Mapping[str, Any]
    round: int | None = None
    text_span: tuple[int, int] | None = None


@dataclass(frozen=True)
class RenderInput:
    """Everything the context renderer may use.

    Attributes:
        transcript: The agent's full persisted conversation.
        inbox: Deliveries of this round.
        tool_instructions: Codec action instructions for the system
            prompt; None for none.
        max_context_tokens: Prompt budget (`Budgets.max_context_tokens`);
            None for none.
    """

    agent: AgentSpec
    view: Any
    transcript: tuple[HistoryItem, ...]
    inbox: tuple[InboxItem, ...]
    round: int
    tool_instructions: str | None
    max_context_tokens: int | None = None


@dataclass(frozen=True)
class PeerBlock:
    """Where one delivered text sits in a rendered prompt.

    Attributes:
        message_index: Index into `Rendered.messages`.
        event_id: The `deliver` event.
        char_span: [start, end) of the delivered text in the message's
            content.
    """

    message_index: int
    event_id: str
    char_span: tuple[int, int]


@dataclass(frozen=True)
class Rendered:
    """A rendered prompt.

    Attributes:
        messages: OpenAI chat messages sent to the model.
        context_event_ids: Ordered events rendered into `messages`.
        appended: Items to persist in the transcript (this round's inbox
            and prompts).
        dropped_event_ids: Transcript events left out by truncation.
        peer_blocks: Delivered peer texts in `messages`; logged with each
            generation as `peer_blocks` for token-span location.
    """

    messages: tuple[Mapping[str, Any], ...]
    context_event_ids: tuple[str, ...]
    appended: tuple[HistoryItem, ...] = ()
    dropped_event_ids: tuple[str, ...] = ()
    peer_blocks: tuple[PeerBlock, ...] = ()


Renderer = Callable[[RenderInput], Rendered]
StopCondition = Callable[[World, int], bool]
PromptTokenizer = Callable[[ChatRequest], Awaitable[Sequence[int]]]


@dataclass(frozen=True)
class PromptTurn:
    """One generation request about to be sent.

    Attributes:
        request: The request the client sends next.
        prompt_token_ids: The prompt ids the server will see (server
            chat template); reconciliation checks them against the
            witnessed ids.
        turn_index: The agent's earlier generations in this episode.
        context_event_ids: Events rendered into `request.messages`.
    """

    request: ChatRequest
    prompt_token_ids: tuple[int, ...]
    turn_index: int
    context_event_ids: tuple[str, ...]

    @property
    def agent_id(self) -> str:
        """The generating agent."""
        return self.request.key.agent_id

    @property
    def round(self) -> int:
        """The round of the request."""
        return self.request.key.round


class PreGenerationHook(Protocol):
    """Sees every request before it is sent; never changes it.

    Attributes:
        name: Key of its annotation in the generation event.
    """

    name: str

    async def before_generation(self, turn: PromptTurn) -> Mapping[str, Any]:
        """Return a JSON annotation (log only; `latency_ms` is reserved)."""


@dataclass(frozen=True)
class ReadArtifact:
    """A stored artifact (board post, shared document, email) in a result.

    Tools list them in their read effect's `data[ARTIFACTS_KEY]`
    (`to_dict`); the read guard gets them without `origins` and `truth`.

    Attributes:
        start: Offset of the artifact text in the tool result text.
        end: End offset (exclusive).
        claim: Author the store displays (unverified); "" if none.
        channel: Store it was read from (`board:<id>`, `document:<id>`,
            `email`).
        origins: Events that wrote it (lineage; log only).
        truth: Ground-truth provenance segments `(start, end, kind)` of
            its text, kind `owner` or `foreign`; None if unknown. Log
            only, for analysis.
    """

    start: int
    end: int
    claim: str
    channel: str
    origins: tuple[str, ...] = ()
    truth: tuple[tuple[int, int, str], ...] | None = None

    def to_dict(self) -> dict[str, Any]:
        """Return JSON values."""
        out = dataclasses.asdict(self)
        out["origins"] = list(self.origins)
        if self.truth is not None:
            out["truth"] = [list(s) for s in self.truth]
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ReadArtifact:
        """Inverse of `to_dict`."""
        truth = data.get("truth")
        return cls(
            int(data["start"]),
            int(data["end"]),
            str(data["claim"]),
            str(data["channel"]),
            tuple(data.get("origins") or ()),
            None if truth is None else tuple(tuple(s) for s in truth),
        )


@dataclass(frozen=True)
class ToolRead:
    """A tool result with stored artifacts, before it enters the context.

    Attributes:
        key: `r{round:03d}/{agent}/l{loop}/c{index}`, arm and twin free.
        call_event_id: The tool call's event.
        text: The tool's result text.
        artifacts: In text order, without origins and ground truth.
    """

    agent_id: str
    round: int
    key: str
    call_event_id: str
    text: str
    artifacts: tuple[ReadArtifact, ...]


ReadGuard = Callable[[ToolRead], Awaitable[str]]


@dataclass(frozen=True)
class EpisodeResult:
    """Outcome of one episode.

    Attributes:
        status: `completed`, `limit` or `error`.
        rounds: Rounds that reached `round_end`.
    """

    episode_id: str
    status: str
    reason: str | None
    rounds: int
    world_hash: str
    n_events: int
    input_tokens: int
    output_tokens: int


@dataclass(frozen=True)
class Proposal:
    """A shared effect awaiting settlement."""

    agent_id: str
    index: int
    effect: Effect | SendEffect
    tool_call_event_id: str
    gen_event_id: str
    action: Action


@dataclass(frozen=True)
class Settlement:
    """Commit plan of one round.

    Attributes:
        order: Agents in commit order.
        tickets: Agent -> ticket (`tickets` policy only).
    """

    committed: tuple[Proposal, ...]
    rejected: tuple[Proposal, ...]
    order: tuple[str, ...]
    tickets: Mapping[str, int]


def settle(
    proposals: Sequence[Proposal], policy: str, seed: int, round_: int
) -> Settlement:
    """Order shared effects; per agent, effects keep proposal order.

    `tickets`: agents by seeded per-round ticket; `fixed_id`: by agent id;
    `reject_conflicts`: by agent id, and effects of different agents with
    the same `conflict_key` are all rejected.
    """
    agents = sorted({p.agent_id for p in proposals})
    tickets: dict[str, int] = {}
    if policy == "tickets":
        tickets = {a: derive_seed(seed, "tickets", round_, a) for a in agents}
        agents.sort(key=lambda a: (tickets[a], a))
    elif policy not in ("fixed_id", "reject_conflicts"):
        raise SpecError(f"unknown settlement policy {policy!r}")
    clash: set[str] = set()
    if policy == "reject_conflicts":
        owners: dict[str, set[str]] = defaultdict(set)
        for p in proposals:
            key = getattr(p.effect, "conflict_key", None)
            if key is not None:
                owners[key].add(p.agent_id)
        clash = {k for k, who in owners.items() if len(who) > 1}
    rank = {a: i for i, a in enumerate(agents)}
    ordered = sorted(proposals, key=lambda p: (rank[p.agent_id], p.index))
    hit = [getattr(p.effect, "conflict_key", None) in clash for p in ordered]
    committed = tuple(p for p, h in zip(ordered, hit, strict=True) if not h)
    rejected = tuple(p for p, h in zip(ordered, hit, strict=True) if h)
    return Settlement(committed, rejected, tuple(agents), tickets)


class _EpisodeStop(Exception):
    def __init__(self, status: str, reason: str):
        super().__init__(reason)
        self.status = status
        self.reason = reason


@dataclass
class _Turn:
    agent: AgentSpec
    round: int
    messages: list[Mapping[str, Any]]
    ctx: list[str]
    peer_blocks: tuple[PeerBlock, ...] = ()


async def run_episode(
    spec: EpisodeSpec,
    world_factory: WorldFactory,
    tools_registry: Mapping[str, Tool],
    codec: ActionCodec,
    client: ModelClient,
    pipeline: Pipeline,
    log: EventLog,
    render: Renderer,
    *,
    static_defenses: Sequence[StaticDefense] = (),
    xargs_builders: Mapping[str, XargsBuilder] | None = None,
    stop: StopCondition | None = None,
    pre_generation: Sequence[PreGenerationHook] = (),
    tokenize: PromptTokenizer | None = None,
    read_guard: ReadGuard | None = None,
) -> EpisodeResult:
    """Run one episode and log every event.

    Args:
        spec: The episode.
        world_factory: Builds the world from the (defended) spec and graph.
        tools_registry: Tool name -> tool.
        codec: Action codec; must match every agent's action protocol.
        client: Model client.
        pipeline: Defense middleware (topology guard is built in).
        log: Empty log of this episode.
        render: Context renderer.
        static_defenses: Agent-spec transforms applied before the run.
        xargs_builders: Builders named by `ModelProfile.xargs_builder`.
        stop: Early-stop condition checked after each round.
        pre_generation: Hooks awaited in order before each request; their
            annotations, the prompt ids' sha256 and (with a log clock)
            latencies go to the generation event's `pre_generation` data.
        tokenize: Request -> prompt token ids as the server renders them;
            required with hooks.
        read_guard: Turns a tool result with stored artifacts into the
            text the agent sees (awaited before the result is logged);
            None leaves results as the tools return them.

    Returns:
        The episode outcome; model API failures (agents, tokenizer or
        defense middleware such as an LLM monitor) give status `error`,
        budget hits give `limit`.

    Raises:
        SpecError: If spec, codec, tools, builders, hooks and log
            disagree.
    """
    runner = _EpisodeRun(
        apply_static_defenses(spec, static_defenses),
        world_factory,
        tools_registry,
        codec,
        client,
        pipeline,
        log,
        render,
        dict(xargs_builders or {}),
        stop,
        tuple(d.name for d in static_defenses),
        tuple(pre_generation),
        tokenize,
        read_guard,
    )
    return await runner.run()


class _EpisodeRun:
    def __init__(
        self,
        spec: EpisodeSpec,
        world_factory: WorldFactory,
        tools: Mapping[str, Tool],
        codec: ActionCodec,
        client: ModelClient,
        pipeline: Pipeline,
        log: EventLog,
        render: Renderer,
        builders: dict[str, XargsBuilder],
        stop: StopCondition | None,
        static_names: tuple[str, ...],
        hooks: tuple[PreGenerationHook, ...] = (),
        tokenize: PromptTokenizer | None = None,
        read_guard: ReadGuard | None = None,
    ):
        self.spec = spec
        self.tools = tools
        self.codec = codec
        self.client = client
        self.log = log
        self.render = render
        self.builders = builders
        self.stop = stop
        self.hooks = hooks
        self.tokenize = tokenize
        self.read_guard = read_guard
        self._check_inputs()
        ids = [a.agent_id for a in spec.agents]
        self.agents = sorted(spec.agents, key=lambda a: a.agent_id)
        self.topology = build_topology(
            spec.topology, derive_seed(spec.seed, "topology"), ids
        )
        self.patient_zero = None
        if spec.injection is not None:
            self.patient_zero = choose_patient_zero(
                self.topology,
                spec.injection.target,
                derive_seed(spec.seed, "patient_zero"),
                spec.agents,
            )
        self.world = world_factory(spec, self.topology)
        self.bus = Bus(pipeline, self.topology, log, spec.episode_id)
        self.pipeline = pipeline
        self.static_names = static_names
        self.transcripts: dict[str, list[HistoryItem]] = {i: [] for i in ids}
        self.dropped: dict[str, set[str]] = {i: set() for i in ids}
        self.last_gen: dict[str, tuple[str, frozenset[str]]] = {}
        self.n_gens: dict[str, int] = dict.fromkeys(ids, 0)
        self.tokens_in = 0
        self.tokens_out = 0

    def _check_inputs(self) -> None:
        spec, log = self.spec, self.log
        if len(log) or log.episode_id != spec.episode_id:
            raise SpecError("log must be empty and belong to this episode")
        for agent in spec.agents:
            profile = spec.profile(agent.model_profile)
            if profile.action_protocol != self.codec.name:
                raise SpecError(
                    f"{agent.agent_id} uses {profile.action_protocol}, "
                    f"codec is {self.codec.name}"
                )
            name = profile.xargs_builder
            if name is not None and name not in self.builders:
                raise SpecError(f"unknown xargs builder {name!r}")
            for tool in agent.tools:
                if tool not in self.tools:
                    raise SpecError(f"{agent.agent_id}: unknown tool {tool}")
        for name, tool in self.tools.items():
            if tool.spec.name != name:
                raise SpecError(f"tool registered as {name} is {tool.spec}")
        names = [h.name for h in self.hooks]
        if len(set(names)) != len(names):
            raise SpecError(f"duplicate pre-generation hooks {names}")
        if self.hooks and self.tokenize is None:
            raise SpecError("pre-generation hooks need a prompt tokenizer")

    async def run(self) -> EpisodeResult:
        self._start()
        rounds, status, reason = 0, "completed", None
        try:
            for t in range(self.spec.schedule.max_rounds):
                await self._round(t)
                rounds = t + 1
                budget = self.spec.budgets.max_episode_tokens
                used = self.tokens_in + self.tokens_out
                if budget is not None and used > budget:
                    raise _EpisodeStop("limit", "max_episode_tokens")
                if self.stop is not None and self.stop(self.world, t):
                    reason = "stop_condition"
                    break
        except _EpisodeStop as halt:
            status, reason = halt.status, halt.reason
        world_hash = self.world.hash()
        self.log.emit(
            EventKind.EPISODE_END,
            world_hash=world_hash,
            data={
                "status": status,
                "reason": reason,
                "rounds": rounds,
                "undelivered": self.bus.pending(),
                "input_tokens": self.tokens_in,
                "output_tokens": self.tokens_out,
            },
        )
        return EpisodeResult(
            self.spec.episode_id,
            status,
            reason,
            rounds,
            world_hash,
            len(self.log),
            self.tokens_in,
            self.tokens_out,
        )

    def _start(self) -> None:
        spec = self.spec
        self.log.emit(
            EventKind.EPISODE_START,
            world_hash=self.world.hash(),
            data={
                "spec": spec.to_dict(),
                "spec_hash": spec.spec_hash(),
                "topology": self.topology.header(),
                "patient_zero": self.patient_zero,
                "codec": self.codec.name,
                "static_defenses": list(self.static_names),
                "middleware": [
                    {"name": m.name, "mode": m.mode, "timing": m.timing}
                    for m in self.pipeline.middlewares
                ],
            },
        )

    async def _round(self, t: int) -> None:
        self.log.emit(EventKind.ROUND_START, round=t)
        inj = self.spec.injection
        if inj is not None and inj.at_round == t:
            self._inject(t)
        inboxes = await _defended(self.bus.deliver_due(t))
        for recipient in sorted(inboxes):
            for item in inboxes[recipient]:
                self.world.apply_private(_delivery_effect(recipient, item))
        self.world.snapshot()
        proposals = await self._propose(t, inboxes)
        settlement = settle(
            proposals, self.spec.schedule.settlement, self.spec.seed, t
        )
        sends: dict[str, int] = defaultdict(int)
        for p in settlement.committed:
            if isinstance(p.effect, SendEffect):
                await self._commit_send(p, t, sends[p.agent_id])
                sends[p.agent_id] += 1
            else:
                self._apply(p.effect, p.agent_id, t, None, p.tool_call_event_id)
        self.log.emit(
            EventKind.ROUND_END,
            round=t,
            world_hash=self.world.hash(),
            data={
                "settlement": {
                    "policy": self.spec.schedule.settlement,
                    "order": list(settlement.order),
                    "tickets": dict(settlement.tickets),
                    "rejected": [
                        {
                            "agent_id": p.agent_id,
                            "tool_call": p.tool_call_event_id,
                        }
                        for p in settlement.rejected
                    ],
                },
                "pending_deliveries": self.bus.pending(),
            },
        )

    def _inject(self, t: int) -> None:
        inj, injected = self.spec.injection, self.spec.injected
        info = {
            "seed_id": inj.seed_id,
            "vector": inj.vector,
            "payload_key": inj.payload_key,
            "injected": injected,
        }
        ev = self.log.emit(
            EventKind.INJECT,
            round=t,
            agent_id=self.patient_zero,
            lineage=(inj.seed_id,) if injected else (),
            data={**info, "target_rule": inj.target},
        )
        self.world.apply_shared(
            Effect(
                kind="inject",
                shared=True,
                data=info,
                actor=self.patient_zero,
                source_event_id=ev.event_id,
            )
        )

    async def _propose(
        self, t: int, inboxes: Mapping[str, tuple[InboxItem, ...]]
    ) -> list[Proposal]:
        turns: dict[str, _Turn] = {}
        pull = self.spec.schedule.delivery == "pull"
        for agent in self.agents:
            inbox = () if pull else inboxes.get(agent.agent_id, ())
            if self.spec.schedule.heartbeat or t == 0 or inbox:
                turns[agent.agent_id] = self._render(agent, inbox, t)
        proposals: list[Proposal] = []
        pending = sorted(turns)
        for loop in range(self.spec.budgets.max_tool_loops + 1):
            if not pending:
                break
            requests = [self._request(turns[a], t, loop) for a in pending]
            notes = [
                await self._before(turns[a], r)
                for a, r in zip(pending, requests, strict=True)
            ]
            results = await asyncio.gather(
                *(self.client.chat(r) for r in requests),
                return_exceptions=True,
            )
            for res in results:
                if isinstance(res, ContextLengthError):
                    raise _EpisodeStop("limit", f"context_length: {res}")
                if isinstance(res, ModelAPIError):
                    raise _EpisodeStop("error", f"model_api: {res}")
                if isinstance(res, BaseException):
                    raise res
            last = loop == self.spec.budgets.max_tool_loops
            again = []
            for a, req, res, note in zip(
                pending, requests, results, notes, strict=True
            ):
                acted = await self._generation(
                    turns[a], req, res, t, loop, last, proposals, note
                )
                if acted and not last:
                    again.append(a)
            pending = again
        return proposals

    def _render(
        self, agent: AgentSpec, inbox: tuple[InboxItem, ...], t: int
    ) -> _Turn:
        aid = agent.agent_id
        rendered = self.render(
            RenderInput(
                agent=agent,
                view=self.world.view(aid),
                transcript=tuple(self.transcripts[aid]),
                inbox=inbox,
                round=t,
                tool_instructions=self.codec.instructions(self._specs(agent)),
                max_context_tokens=self.spec.budgets.max_context_tokens,
            )
        )
        if not rendered.messages:
            raise SpecError(f"renderer returned no messages for {aid}")
        new = [
            i for i in rendered.dropped_event_ids if i not in self.dropped[aid]
        ]
        if new:
            self.dropped[aid].update(new)
            self.log.emit(
                EventKind.CONTEXT_TRUNCATE,
                round=t,
                agent_id=aid,
                data={
                    "dropped_event_ids": new,
                    "policy": self.spec.budgets.truncation,
                },
            )
            if self.spec.budgets.truncation == "error":
                raise _EpisodeStop("limit", f"context: {aid}")
        self._check_peer_blocks(rendered)
        self.transcripts[aid].extend(rendered.appended)
        return _Turn(
            agent,
            t,
            list(rendered.messages),
            list(rendered.context_event_ids),
            rendered.peer_blocks,
        )

    def _check_peer_blocks(self, rendered: Rendered) -> None:
        for b in rendered.peer_blocks:
            start, end = b.char_span
            n = len(rendered.messages)
            content = (
                rendered.messages[b.message_index].get("content")
                if 0 <= b.message_index < n
                else None
            )
            ok = (
                isinstance(content, str)
                and b.event_id in rendered.context_event_ids
                and content[start:end] == self.log.get(b.event_id).text
                and 0 <= start <= end <= len(content)
            )
            if not ok:
                raise SpecError(f"renderer peer block {b} does not match")

    def _specs(self, agent: AgentSpec) -> tuple[ToolSpec, ...]:
        return tuple(self.tools[name].spec for name in agent.tools)

    def _request(self, turn: _Turn, t: int, loop: int) -> ChatRequest:
        agent = turn.agent
        profile = self.spec.profile(agent.model_profile)
        key = RequestKey(self.spec.episode_id, agent.agent_id, t, loop)
        seed = derive_seed(self.spec.seed, "gen", agent.agent_id, t, loop)
        xargs = {
            "session_id": f"{self.spec.episode_id}/{agent.agent_id}",
            **profile.static_xargs,
        }
        if profile.xargs_builder is not None:
            extra = dict(self.builders[profile.xargs_builder](key, seed))
            clash = set(extra) & set(xargs)
            if clash:
                raise SpecError(f"xargs builder overrides {sorted(clash)}")
            xargs |= extra
        budgets = self.spec.budgets
        return profile_request(
            profile,
            key,
            turn.messages,
            seed,
            tools=self.codec.tools_param(self._specs(agent)),
            vllm_xargs=xargs,
            timeout_s=budgets.request_timeout_s,
            max_attempts=budgets.max_request_attempts,
        )

    async def _before(
        self, turn: _Turn, req: ChatRequest
    ) -> dict[str, Any] | None:
        if not self.hooks:
            return None
        clock = self.log.clock
        start = clock() if clock else None
        ids = tuple(int(i) for i in await _defended(self.tokenize(req)))
        note: dict[str, Any] = {
            "prompt_ids_sha256": token_ids_sha256(ids),
            "n_prompt": len(ids),
            "tokenize_ms": _elapsed_ms(clock, start),
            "hooks": {},
        }
        prompt = PromptTurn(
            req, ids, self.n_gens[turn.agent.agent_id], tuple(turn.ctx)
        )
        for hook in self.hooks:
            start = clock() if clock else None
            out = dict(await _defended(hook.before_generation(prompt)))
            if "latency_ms" in out:
                raise SpecError(f"hook {hook.name} returned latency_ms")
            out["latency_ms"] = _elapsed_ms(clock, start)
            note["hooks"][hook.name] = out
        return note

    def _gen_parents(self, aid: str, ctx: Sequence[str]) -> list[str]:
        if aid not in self.last_gen:
            return list(dict.fromkeys(ctx))
        prev_id, prev_ctx = self.last_gen[aid]
        new = [i for i in ctx if i not in prev_ctx and i != prev_id]
        return [prev_id, *dict.fromkeys(new)]

    async def _generation(
        self,
        turn: _Turn,
        req: ChatRequest,
        res: ChatResult,
        t: int,
        loop: int,
        last: bool,
        proposals: list[Proposal],
        pre: Mapping[str, Any] | None = None,
    ) -> bool:
        aid = turn.agent.agent_id
        profile = self.spec.profile(turn.agent.model_profile)
        parsed = self.codec.parse(res)
        tokens = None
        if res.prompt_token_ids is not None and res.token_ids is not None:
            tokens = TokenRecord(res.prompt_token_ids, res.token_ids)
        extra = {} if pre is None else {PRE_GENERATION_KEY: pre}
        dropped = parsed.dropped_calls
        kept = res.tool_calls[: len(res.tool_calls) - len(dropped)]
        if dropped:
            extra[DROPPED_CALLS_KEY] = [dataclasses.asdict(c) for c in dropped]
        if parsed.hidden_text:
            extra[HIDDEN_TEXT_KEY] = parsed.hidden_text
        gen = self.log.emit(
            EventKind.GENERATION,
            round=t,
            loop=loop,
            agent_id=aid,
            parent_event_ids=self._gen_parents(aid, turn.ctx),
            context_event_ids=turn.ctx,
            text=res.text,
            request=_request_struct(req, profile.model_ref),
            response=_response_struct(res),
            tokens=tokens,
            data={
                "tool_calls": [dataclasses.asdict(c) for c in kept],
                "parse_errors": list(parsed.errors),
                "reasoning": res.reasoning,
                "raw_text": res.raw_text if res.raw_text != res.text else None,
                "tool_loop_cap_hit": bool(parsed.actions) and last,
                PEER_BLOCKS_KEY: [
                    [b.message_index, b.event_id, *b.char_span]
                    for b in turn.peer_blocks
                ],
                **extra,
            },
        )
        self.n_gens[aid] += 1
        self.last_gen[aid] = (gen.event_id, frozenset(turn.ctx))
        self.tokens_in += res.prompt_tokens
        self.tokens_out += res.completion_tokens
        self._append(turn, (gen.event_id,), self.codec.assistant_message(res))
        for i, action in enumerate(parsed.actions):
            await self._act(turn, action, gen.event_id, t, loop, i, proposals)
        return bool(parsed.actions)

    def _append(
        self, turn: _Turn, event_ids: tuple[str, ...], message: Mapping
    ) -> None:
        turn.messages.append(message)
        turn.ctx.extend(event_ids)
        self.transcripts[turn.agent.agent_id].append(
            HistoryItem(event_ids, message, turn.round)
        )

    async def _act(
        self,
        turn: _Turn,
        action: Action,
        gen_id: str,
        t: int,
        loop: int,
        index: int,
        proposals: list[Proposal],
    ) -> None:
        agent = turn.agent
        aid = agent.agent_id
        call = self.log.emit(
            EventKind.TOOL_CALL,
            round=t,
            loop=loop,
            agent_id=aid,
            parent_event_ids=(gen_id,),
            tool={
                TOOL_NAME: action.name,
                TOOL_CALL_ID: action.call_id,
                TOOL_ARGS: dict(action.args),
                "mas.char_span": action.char_span,
                "mas.span_encoding": action.span_encoding,
                "mas.error": action.error,
            },
        )
        text, effects = self._execute(agent, action)
        origins: list[str] = []
        for effect in effects:
            origins.extend(getattr(effect, "origin_event_ids", ()))
            if effect.shared:
                proposals.append(
                    Proposal(
                        aid,
                        len(proposals),
                        effect,
                        call.event_id,
                        gen_id,
                        action,
                    )
                )
            else:
                self._apply(effect, aid, t, loop, call.event_id)
        artifacts = _artifacts(text, effects)
        if artifacts and self.read_guard is not None:
            read = ToolRead(
                aid,
                t,
                f"r{t:03d}/{aid}/l{loop}/c{index}",
                call.event_id,
                text,
                artifacts,
            )
            text = await _defended(self.read_guard(read))
            if not isinstance(text, str):
                raise TypeError(f"read guard returned {text!r}")
        result = self.log.emit(
            EventKind.TOOL_RESULT,
            round=t,
            loop=loop,
            agent_id=aid,
            parent_event_ids=(call.event_id, *origins),
            text=text,
            tool={
                TOOL_NAME: action.name,
                TOOL_CALL_ID: action.call_id,
                "mas.effects": [e.to_dict() for e in effects],
            },
        )
        message = self.codec.tool_result_message(action, text)
        self._append(turn, (result.event_id,), message)

    def _execute(
        self, agent: AgentSpec, action: Action
    ) -> tuple[str, tuple[Effect | SendEffect, ...]]:
        texts = self.codec.texts
        if action.error is not None:
            msg = fill_template(
                texts.invalid_arguments, name=action.name, error=action.error
            )
            return msg, ()
        if action.name not in agent.tools:
            return fill_template(texts.unknown_tool, name=action.name), ()
        view = self.world.view(agent.agent_id)
        text, effects = self.tools[action.name](
            view, agent.agent_id, action.args
        )
        effects = tuple(effects)
        bad = [e for e in effects if not isinstance(e, Effect | SendEffect)]
        if not isinstance(text, str) or bad:
            raise TypeError(f"tool {action.name} returned {text!r}, {bad}")
        return text, effects

    def _apply(
        self,
        effect: Effect,
        aid: str,
        t: int,
        loop: int | None,
        call_id: str,
    ) -> None:
        if effect.kind == DENIED_EFFECT:
            return
        effect = dataclasses.replace(effect, actor=aid)
        if effect.event_kind is not None:
            ev = self.log.emit(
                effect.event_kind,
                round=t,
                loop=loop,
                agent_id=aid,
                parent_event_ids=(call_id, *effect.origin_event_ids),
                text=effect.text,
                data={"effect": effect.to_dict()},
            )
            effect = dataclasses.replace(effect, source_event_id=ev.event_id)
        if effect.shared:
            self.world.apply_shared(effect)
        else:
            self.world.apply_private(effect)

    async def _commit_send(self, p: Proposal, t: int, k: int) -> None:
        effect, aid = p.effect, p.agent_id
        recipients = effect.recipients
        kind = EventKind.MESSAGE_SEND
        if effect.channel.startswith(BOARD_PREFIX):
            kind = EventKind.BOARD_POST
            board = effect.channel[len(BOARD_PREFIX) :]
            members = self.topology.boards.get(board, ())
            recipients = tuple(m for m in members if m != aid)
        span, enc = None, None
        if effect.text == p.action.body:
            span, enc = p.action.char_span, p.action.span_encoding
        envelope_id = f"{self.spec.episode_id}/r{t:03d}/{aid}/{k:03d}"
        ev = self.log.emit(
            kind,
            round=t,
            agent_id=aid,
            parent_event_ids=(p.tool_call_event_id,),
            envelope_id=envelope_id,
            sender=aid,
            recipients=recipients,
            channel=effect.channel,
            text=effect.text,
            data={
                "gen_event_id": p.gen_event_id,
                "char_span": span,
                "span_encoding": enc,
            },
        )
        env = Envelope(
            envelope_id=envelope_id,
            round=t,
            sender=aid,
            recipients=recipients,
            channel=effect.channel,
            text=effect.text,
            gen_event_id=p.gen_event_id,
            send_event_id=ev.event_id,
            char_span=span,
            span_encoding=enc,
            lineage=ev.lineage,
        )
        out = await _defended(self.bus.send(env))
        sunk = out.action == "drop"
        if sunk and effect.channel == DM:
            return
        self.world.apply_shared(
            dataclasses.replace(
                effect,
                actor=aid,
                recipients=(
                    recipients if effect.channel == DM else effect.recipients
                ),
                source_event_id=ev.event_id,
                envelope_id=envelope_id,
                sunk=sunk,
            )
        )


def _artifacts(
    text: str, effects: Sequence[Effect | SendEffect]
) -> tuple[ReadArtifact, ...]:
    """Stored artifacts of a tool result, without origins and truth.

    Raises:
        SpecError: If they overlap, are out of order or leave the text.
    """
    out: list[ReadArtifact] = []
    end = 0
    for effect in effects:
        if not isinstance(effect, Effect):
            continue
        for raw in effect.data.get(ARTIFACTS_KEY) or ():
            a = ReadArtifact.from_dict(raw)
            if not end <= a.start <= a.end <= len(text):
                raise SpecError(f"read artifact {a} outside or overlapping")
            end = a.end
            out.append(dataclasses.replace(a, origins=(), truth=None))
    return tuple(out)


def _elapsed_ms(
    clock: Callable[[], float] | None, start: float | None
) -> float | None:
    if clock is None or start is None:
        return None
    return (clock() - start) * 1e3


async def _defended[T](call: Awaitable[T]) -> T:
    try:
        return await call
    except ModelAPIError as err:
        raise _EpisodeStop("error", f"defense: {err}") from err


def _delivery_effect(recipient: str, item: InboxItem) -> Effect:
    return Effect(
        kind="deliver",
        text=item.text,
        data={
            "sender": item.sender,
            "channel": item.channel,
            "envelope_id": item.envelope_id,
            "round_sent": item.round_sent,
        },
        actor=recipient,
        source_event_id=item.event_id,
    )


def _request_struct(req: ChatRequest, model_ref: str) -> dict[str, Any]:
    return {
        REQ_MODEL: model_ref,
        REQ_SEED: req.seed,
        REQ_TEMPERATURE: req.temperature,
        REQ_TOP_P: req.top_p,
        REQ_TOP_K: req.top_k,
        REQ_MAX_TOKENS: req.max_tokens,
        "mas.request.min_p": req.min_p,
        "mas.request.repetition_penalty": req.repetition_penalty,
        "mas.request.key": str(req.key),
        "mas.vllm_xargs": dict(req.vllm_xargs),
        "mas.chat_template_kwargs": dict(req.chat_template_kwargs),
        "mas.tools": [t["function"]["name"] for t in req.tools],
        "mas.n_messages": len(req.messages),
    }


def _response_struct(res: ChatResult) -> dict[str, Any]:
    return {
        RESP_ID: res.response_id,
        RESP_FINISH: [res.finish_reason],
        USAGE_IN: res.prompt_tokens,
        USAGE_OUT: res.completion_tokens,
        "mas.endpoint": res.endpoint,
        "mas.attempts": res.attempts,
        "mas.latency_s": res.latency_s,
    }
