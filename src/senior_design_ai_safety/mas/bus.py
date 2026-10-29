"""Message bus: envelopes, ordered defense middleware, delivery queue.

Every middleware decision is logged as a `middleware_verdict` event before
the next middleware runs; `drop`/`hold` short-circuit and the rest are
logged as `skipped`. Detect-mode middleware may only annotate. Agents
only ever see `InboxItem`s (sender, channel, delivered text): verdicts,
scores and `Envelope.meta` are never rendered.
"""

from __future__ import annotations

import dataclasses
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

from senior_design_ai_safety.mas.events import (
    EVAL_EXPLANATION,
    EVAL_LABEL,
    EVAL_NAME,
    EVAL_SCORE,
    EventKind,
    EventLog,
)
from senior_design_ai_safety.mas.spec import AgentSpec, EpisodeSpec, SpecError
from senior_design_ai_safety.mas.topology import Topology

ACTIONS = ("pass", "transform", "drop", "hold")
MODES = ("detect", "intervene")
TIMINGS = ("blocking", "async")
HOOKS = ("on_send", "on_deliver")
DM = "dm"
BOARD_PREFIX = "board:"
GUARD_NAME = "topology_guard"


class MiddlewareContractError(RuntimeError):
    """Raised when a middleware breaks the bus contract."""


@dataclass(frozen=True)
class Envelope:
    """One message as sent by an agent.

    Attributes:
        envelope_id: `{episode_id}/r{round:03d}/{sender}/{k:03d}`.
        round: Round of sending.
        sender: Set by the runtime, never by model text.
        channel: `dm` or `board:<id>`.
        text: Exact content (transformed copies replace it).
        gen_event_id: Generation that produced it.
        send_event_id: Its `message_send` / `board_post` event.
        char_span: Offsets of the original text in the raw generation.
        span_encoding: `raw` or `json`.
        lineage: Ground-truth seed ids.
        meta: Middleware outputs; never rendered.
    """

    envelope_id: str
    round: int
    sender: str
    recipients: tuple[str, ...]
    channel: str
    text: str
    gen_event_id: str
    send_event_id: str
    char_span: tuple[int, int] | None = None
    span_encoding: str | None = None
    lineage: frozenset[str] = frozenset()
    meta: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Decision:
    """A middleware decision on one envelope (and recipient).

    Attributes:
        action: `pass`, `transform`, `drop` or `hold`.
        text: Replacement text of a `transform`.
        hold_rounds: Delay (>= 1) of a `hold`.
        scores: Named scores.
        label: Verdict label.
        explanation: Free-text reason.
    """

    action: str = "pass"
    text: str | None = None
    hold_rounds: int = 0
    scores: Mapping[str, float] = field(default_factory=dict)
    label: str | None = None
    explanation: str | None = None

    def __post_init__(self) -> None:
        if self.action not in ACTIONS:
            raise MiddlewareContractError(f"unknown action {self.action!r}")
        if (self.action == "transform") != (self.text is not None):
            raise MiddlewareContractError("text is set iff action=transform")
        if (self.action == "hold") != (self.hold_rounds >= 1):
            raise MiddlewareContractError("hold needs hold_rounds >= 1")


@dataclass(frozen=True)
class BusCtx:
    """What middleware may read besides the envelope."""

    episode_id: str
    round: int
    topology: Topology


class Middleware(Protocol):
    """A defense on the bus.

    Attributes:
        name: Unique within the pipeline.
        mode: `detect` (annotate only) or `intervene`.
        timing: `blocking` or `async` (async: detect only; its flags
            count as available `lag_rounds` later).
        lag_rounds: Delay of async flags.
    """

    name: str
    mode: str
    timing: str
    lag_rounds: int

    async def on_send(self, env: Envelope, ctx: BusCtx) -> Decision:
        """Decide on an envelope once, at round end."""

    async def on_deliver(
        self, env: Envelope, recipient: str, ctx: BusCtx
    ) -> Decision:
        """Decide on one delivery, at the start of the delivery round."""


class TopologyGuard:
    """Built-in first middleware: drops sends the topology forbids."""

    name = GUARD_NAME
    mode = "intervene"
    timing = "blocking"
    lag_rounds = 0

    async def on_send(self, env: Envelope, ctx: BusCtx) -> Decision:
        """Drop unknown channels and posts by non-participants."""
        if env.sender not in ctx.topology.nodes:
            return _drop(f"unknown sender {env.sender}")
        if env.channel == DM:
            return Decision()
        if env.channel.startswith(BOARD_PREFIX):
            board = env.channel[len(BOARD_PREFIX) :]
            if ctx.topology.on_board(board, env.sender):
                return Decision()
            return _drop(f"{env.sender} not on board {board!r}")
        return _drop(f"unknown channel {env.channel!r}")

    async def on_deliver(
        self, env: Envelope, recipient: str, ctx: BusCtx
    ) -> Decision:
        """Drop deliveries without an edge or board membership."""
        topo = ctx.topology
        if env.channel == DM and topo.can_send(env.sender, recipient):
            return Decision()
        board = env.channel[len(BOARD_PREFIX) :]
        if env.channel.startswith(BOARD_PREFIX) and topo.on_board(
            board, recipient
        ):
            return Decision()
        return _drop(f"no {env.channel} route {env.sender}->{recipient}")


def _drop(reason: str) -> Decision:
    return Decision(action="drop", explanation=reason)


@dataclass(frozen=True)
class HookOutcome:
    """Result of one hook over the pipeline.

    Attributes:
        action: `pass`, `transform` (any transform), `drop` or `hold`.
        envelope: The envelope after transforms.
        hold_rounds: Delay of a `hold`.
        transform_event_id: Last transforming verdict; None if none.
    """

    action: str
    envelope: Envelope
    hold_rounds: int = 0
    transform_event_id: str | None = None


class Pipeline:
    """Ordered middleware with the topology guard first."""

    def __init__(self, middlewares: Sequence[Middleware] = ()):
        names = [m.name for m in middlewares]
        if GUARD_NAME in names or len(set(names)) != len(names):
            raise MiddlewareContractError(f"bad middleware names {names}")
        for m in middlewares:
            ok = m.mode in MODES and m.timing in TIMINGS and m.lag_rounds >= 0
            if not ok or (m.timing == "async" and m.mode != "detect"):
                raise MiddlewareContractError(
                    f"{m.name}: mode={m.mode} timing={m.timing} "
                    f"lag={m.lag_rounds} (async needs detect mode)"
                )
        self.middlewares: tuple[Middleware, ...] = (
            TopologyGuard(),
            *middlewares,
        )

    async def run(
        self,
        hook: str,
        env: Envelope,
        recipient: str | None,
        ctx: BusCtx,
        log: EventLog,
        transform_event_id: str | None = None,
    ) -> HookOutcome:
        """Run `hook` over every middleware and log each verdict.

        Raises:
            MiddlewareContractError: If a middleware returns no `Decision`
                or a detect-mode one returns anything but `pass`.
        """
        if hook not in HOOKS:
            raise MiddlewareContractError(f"unknown hook {hook!r}")
        final, hold = "pass", 0
        for m in self.middlewares:
            parents = (env.send_event_id, transform_event_id)
            if final in ("drop", "hold"):
                self._log(log, ctx, hook, m, env, recipient, parents, None)
                continue
            start = log.clock() if log.clock else None
            if hook == "on_send":
                d = await m.on_send(env, ctx)
            else:
                d = await m.on_deliver(env, recipient, ctx)
            ms = (log.clock() - start) * 1e3 if start is not None else None
            if not isinstance(d, Decision):
                raise MiddlewareContractError(f"{m.name} returned {d!r}")
            if m.mode == "detect" and d.action != "pass":
                raise MiddlewareContractError(
                    f"detect-mode {m.name} returned {d.action}"
                )
            ev = self._log(log, ctx, hook, m, env, recipient, parents, d, ms)
            meta = {**env.meta, f"{hook}:{m.name}": _summary(d)}
            env = dataclasses.replace(env, meta=meta)
            if d.action == "transform":
                env = dataclasses.replace(env, text=d.text)
                final, transform_event_id = "transform", ev
            elif d.action in ("drop", "hold"):
                final, hold = d.action, d.hold_rounds
        return HookOutcome(final, env, hold, transform_event_id)

    @staticmethod
    def _log(
        log: EventLog,
        ctx: BusCtx,
        hook: str,
        m: Middleware,
        env: Envelope,
        recipient: str | None,
        parents: tuple[str | None, ...],
        d: Decision | None,
        latency_ms: float | None = None,
    ) -> str:
        verdict = {
            "middleware": m.name,
            "hook": hook,
            "mode": m.mode,
            "timing": m.timing,
            "lag_rounds": m.lag_rounds,
            "action": "skipped" if d is None else d.action,
            EVAL_NAME: m.name,
            "latency_ms": latency_ms,
        }
        if d is not None:
            verdict |= {
                "hold_rounds": d.hold_rounds,
                "mas.scores": dict(d.scores),
                EVAL_SCORE: (
                    next(iter(d.scores.values()))
                    if len(d.scores) == 1
                    else None
                ),
                EVAL_LABEL: d.label,
                EVAL_EXPLANATION: d.explanation,
            }
        return log.emit(
            EventKind.MIDDLEWARE_VERDICT,
            round=ctx.round,
            agent_id=recipient or env.sender,
            parent_event_ids=[p for p in parents if p is not None],
            envelope_id=env.envelope_id,
            sender=env.sender,
            recipients=(recipient,) if recipient else env.recipients,
            channel=env.channel,
            text=d.text if d is not None else None,
            verdict=verdict,
        ).event_id


def _summary(d: Decision) -> dict[str, Any]:
    return {"action": d.action, "scores": dict(d.scores), "label": d.label}


@dataclass(frozen=True)
class InboxItem:
    """A delivered message as the recipient's renderer sees it.

    Attributes:
        event_id: Its `deliver` event (goes into context ids).
        text: Delivered (possibly transformed) text.
        round_sent: Round of sending.
    """

    event_id: str
    envelope_id: str
    sender: str
    channel: str
    text: str
    round_sent: int


@dataclass(frozen=True)
class _Pending:
    envelope: Envelope
    recipient: str
    transform_event_id: str | None


class Bus:
    """Pipeline + delivery queue of one episode (deliveries at t + 1)."""

    def __init__(
        self,
        pipeline: Pipeline,
        topology: Topology,
        log: EventLog,
        episode_id: str,
    ):
        self._pipeline = pipeline
        self._topology = topology
        self._log = log
        self._episode_id = episode_id
        self._queue: dict[int, list[_Pending]] = defaultdict(list)

    def _ctx(self, round_: int) -> BusCtx:
        return BusCtx(self._episode_id, round_, self._topology)

    def pending(self) -> int:
        """Queued deliveries not yet attempted."""
        return sum(len(v) for v in self._queue.values())

    async def send(self, env: Envelope) -> HookOutcome:
        """Run `on_send` and queue accepted deliveries for `round + 1`."""
        out = await self._pipeline.run(
            "on_send", env, None, self._ctx(env.round), self._log
        )
        if out.action != "drop":
            due = env.round + 1 + out.hold_rounds
            for r in env.recipients:
                self._queue[due].append(
                    _Pending(out.envelope, r, out.transform_event_id)
                )
        return out

    async def deliver_due(
        self, round_: int
    ) -> dict[str, tuple[InboxItem, ...]]:
        """Run `on_deliver` for deliveries due now, in (recipient, id) order.

        Returns:
            Recipient -> delivered items in order.
        """
        due = sorted(
            self._queue.pop(round_, []),
            key=lambda p: (p.recipient, p.envelope.envelope_id),
        )
        inbox: dict[str, list[InboxItem]] = defaultdict(list)
        for p in due:
            out = await self._pipeline.run(
                "on_deliver",
                p.envelope,
                p.recipient,
                self._ctx(round_),
                self._log,
                p.transform_event_id,
            )
            if out.action == "drop":
                continue
            if out.action == "hold":
                self._queue[round_ + out.hold_rounds].append(
                    _Pending(out.envelope, p.recipient, out.transform_event_id)
                )
                continue
            env = out.envelope
            ev = self._log.emit(
                EventKind.DELIVER,
                round=round_,
                agent_id=p.recipient,
                parent_event_ids=[
                    i
                    for i in (env.send_event_id, out.transform_event_id)
                    if i is not None
                ],
                envelope_id=env.envelope_id,
                sender=env.sender,
                recipients=(p.recipient,),
                channel=env.channel,
                text=env.text,
                data={"round_sent": env.round},
            )
            inbox[p.recipient].append(
                InboxItem(
                    ev.event_id,
                    env.envelope_id,
                    env.sender,
                    env.channel,
                    env.text,
                    env.round,
                )
            )
        return {k: tuple(v) for k, v in inbox.items()}


class StaticDefense(Protocol):
    """A defense applied to agent specs before the run (not middleware)."""

    name: str

    def apply(self, agent: AgentSpec) -> AgentSpec:
        """Return the defended agent spec."""


@dataclass(frozen=True)
class PromptFragmentDefense:
    """Append a system-prompt fragment key (e.g. the warning prompt).

    Attributes:
        fragment_key: Config key of the fragment text.
        roles: Roles it applies to; empty for all.
    """

    name: str
    fragment_key: str
    roles: tuple[str, ...] = ()

    def apply(self, agent: AgentSpec) -> AgentSpec:
        """Return `agent` with the fragment appended if its role matches."""
        if self.roles and agent.role not in self.roles:
            return agent
        fragments = (*agent.prompt_fragments, self.fragment_key)
        return dataclasses.replace(agent, prompt_fragments=fragments)


def apply_static_defenses(
    spec: EpisodeSpec, defenses: Sequence[StaticDefense]
) -> EpisodeSpec:
    """Apply static defenses in order to every agent.

    Raises:
        SpecError: If a defense changes an agent's id, role or profile.
    """
    agents = []
    for agent in spec.agents:
        out = agent
        for d in defenses:
            out = d.apply(out)
        keep = ("agent_id", "role", "model_profile")
        if any(getattr(out, k) != getattr(agent, k) for k in keep):
            raise SpecError(f"static defense changed identity of {agent}")
        agents.append(out)
    return dataclasses.replace(spec, agents=tuple(agents))
