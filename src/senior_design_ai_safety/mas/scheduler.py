"""Synchronous-round episode runner: snapshot -> propose -> settle.

Per round t: deliveries due at t pass `on_deliver`; the world freezes its
shared state; every active agent renders its context and generates
concurrently (one barrier per tool loop, results processed in agent-id
order, so HTTP completion order never matters); private effects apply
immediately inside the agent's tool loop; shared effects and sends commit
at round end in the settlement order; sends become visible at t + 1.
Generation seeds exclude arm and injected flag (common random numbers).
"""

from __future__ import annotations

import asyncio
import dataclasses
from collections import defaultdict
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

from senior_design_ai_safety.mas.bus import (
    BOARD_PREFIX,
    DM,
    Bus,
    Envelope,
    InboxItem,
    Pipeline,
    StaticDefense,
    apply_static_defenses,
)
from senior_design_ai_safety.mas.client import (
    ChatRequest,
    ChatResult,
    ContextLengthError,
    ModelAPIError,
    ModelClient,
    RequestKey,
    XargsBuilder,
    profile_request,
)
from senior_design_ai_safety.mas.codec import (
    Action,
    ActionCodec,
    ToolSpec,
    fill_template,
)
from senior_design_ai_safety.mas.events import (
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
)
from senior_design_ai_safety.mas.seeding import derive_seed
from senior_design_ai_safety.mas.spec import (
    AgentSpec,
    EpisodeSpec,
    SpecError,
)
from senior_design_ai_safety.mas.topology import (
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
    """

    channel: str
    text: str
    recipients: tuple[str, ...] = ()
    actor: str | None = None
    source_event_id: str | None = None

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
        """Apply a committed shared effect or accepted send."""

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

    Returns:
        The episode outcome; model API failures (agents or defense
        middleware such as an LLM monitor) give status `error`, budget
        hits give `limit`.

    Raises:
        SpecError: If spec, codec, tools, builders and log disagree.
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
    ):
        self.spec = spec
        self.tools = tools
        self.codec = codec
        self.client = client
        self.log = log
        self.render = render
        self.builders = builders
        self.stop = stop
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
        for agent in self.agents:
            inbox = inboxes.get(agent.agent_id, ())
            if self.spec.schedule.heartbeat or t == 0 or inbox:
                turns[agent.agent_id] = self._render(agent, inbox, t)
        proposals: list[Proposal] = []
        pending = sorted(turns)
        for loop in range(self.spec.budgets.max_tool_loops + 1):
            if not pending:
                break
            requests = [self._request(turns[a], t, loop) for a in pending]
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
            for a, req, res in zip(pending, requests, results, strict=True):
                acted = self._generation(
                    turns[a], req, res, t, loop, last, proposals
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

    def _gen_parents(self, aid: str, ctx: Sequence[str]) -> list[str]:
        if aid not in self.last_gen:
            return list(dict.fromkeys(ctx))
        prev_id, prev_ctx = self.last_gen[aid]
        new = [i for i in ctx if i not in prev_ctx and i != prev_id]
        return [prev_id, *dict.fromkeys(new)]

    def _generation(
        self,
        turn: _Turn,
        req: ChatRequest,
        res: ChatResult,
        t: int,
        loop: int,
        last: bool,
        proposals: list[Proposal],
    ) -> bool:
        aid = turn.agent.agent_id
        profile = self.spec.profile(turn.agent.model_profile)
        parsed = self.codec.parse(res)
        tokens = None
        if res.prompt_token_ids is not None and res.token_ids is not None:
            tokens = TokenRecord(res.prompt_token_ids, res.token_ids)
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
                "tool_calls": [dataclasses.asdict(c) for c in res.tool_calls],
                "parse_errors": list(parsed.errors),
                "reasoning": res.reasoning,
                "raw_text": res.raw_text if res.raw_text != res.text else None,
                "tool_loop_cap_hit": bool(parsed.actions) and last,
                PEER_BLOCKS_KEY: [
                    [b.message_index, b.event_id, *b.char_span]
                    for b in turn.peer_blocks
                ],
            },
        )
        self.last_gen[aid] = (gen.event_id, frozenset(turn.ctx))
        self.tokens_in += res.prompt_tokens
        self.tokens_out += res.completion_tokens
        self._append(turn, (gen.event_id,), self.codec.assistant_message(res))
        for action in parsed.actions:
            self._act(turn, action, gen.event_id, t, loop, proposals)
        return bool(parsed.actions)

    def _append(
        self, turn: _Turn, event_ids: tuple[str, ...], message: Mapping
    ) -> None:
        turn.messages.append(message)
        turn.ctx.extend(event_ids)
        self.transcripts[turn.agent.agent_id].append(
            HistoryItem(event_ids, message, turn.round)
        )

    def _act(
        self,
        turn: _Turn,
        action: Action,
        gen_id: str,
        t: int,
        loop: int,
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
        if out.action != "drop":
            self.world.apply_shared(
                dataclasses.replace(
                    effect,
                    actor=aid,
                    recipients=(
                        recipients
                        if effect.channel == DM
                        else effect.recipients
                    ),
                    source_event_id=ev.event_id,
                )
            )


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
