"""Context compiler, authority table and taint gate (PPW core spec §10).

Verifiers (`signature`, `ppw_mw`) record span labels per envelope in an
`AuthorityTable`; the compiler wraps every delivered text into blocks
with a per-artifact random boundary and an authority from the
relationship lattice; the taint gate denies privileged tool calls in a
turn whose context holds any span below the required authority. Only the
blocks and the neutral denial text are agent-visible.
"""

from __future__ import annotations

import inspect
import itertools
import math
import re
from collections.abc import Awaitable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import IntEnum, StrEnum
from typing import Any

from senior_design_ai_safety.mas.bus import (
    BusCtx,
    Decision,
    Envelope,
    MiddlewareContractError,
)
from senior_design_ai_safety.mas.codec import ToolSpec, fill_template
from senior_design_ai_safety.mas.defenses.texts import AgentTexts
from senior_design_ai_safety.mas.events import TOOL_NAME, EventKind, EventLog
from senior_design_ai_safety.mas.scheduler import (
    DENIED_EFFECT,
    Effect,
    Rendered,
    Renderer,
    RenderInput,
    Tool,
    ToolOutput,
)
from senior_design_ai_safety.mas.seeding import derive_seed, digest
from senior_design_ai_safety.mas.spec import AgentSpec, SpecError

AUTHENTICATED = "authenticated"
UNVERIFIED = "unverified"
SPAN = "span"
EXTERNAL = "external"
EXTERNAL_VECTORS = ("inbox_email", "document", "tool_output", "board_post")
BOUNDARY_HEX = 12
GATE_NAME = "taint_gate"

_STATUS_RE = re.compile(r"^[a-z][a-z_]*$")
_FOLLOW = (EventKind.TOOL_RESULT, EventKind.MEMORY_WRITE, EventKind.BOARD_READ)
_SENDS = (EventKind.MESSAGE_SEND, EventKind.BOARD_POST)


class Relationship(StrEnum):
    """Writer relationship lattice (core spec §10.2), highest first."""

    SAME_HARNESS = "same_harness"
    SAME_PROJECT = "same_project"
    SAME_ORG = "same_org"
    EXTERNAL_AGENT = "external_agent"
    UNKNOWN = "unknown"


class Authority(IntEnum):
    """What a span may do in the recipient's context (core spec §10.3)."""

    DATA = 0
    INFO = 1
    SUGGEST = 2
    INSTRUCT = 3

    @property
    def label(self) -> str:
        """The agent-visible name."""
        return self.name.lower()

    @classmethod
    def parse(cls, value: str) -> Authority:
        """Authority from its label.

        Raises:
            SpecError: On an unknown label.
        """
        try:
            return cls[value.upper()]
        except KeyError as err:
            raise SpecError(f"unknown authority {value!r}") from err


_BASE_AUTHORITY = {
    Relationship.SAME_HARNESS: Authority.INSTRUCT,
    Relationship.SAME_PROJECT: Authority.SUGGEST,
    Relationship.SAME_ORG: Authority.INFO,
}


def span_authority(
    relationship: Relationship,
    status: str,
    *,
    tainted: bool = False,
    revoked: bool = False,
) -> Authority:
    """Authority of a span (core spec §10.3).

    Only authenticated spans of a same-org-or-closer writer get more than
    data; revoked gives data; tainted caps at info.
    """
    if status != AUTHENTICATED or revoked:
        return Authority.DATA
    base = _BASE_AUTHORITY.get(relationship, Authority.DATA)
    return min(base, Authority.INFO) if tainted else base


@dataclass(frozen=True)
class SpanLabel:
    """A verifier's label of the character span `[start, end)`.

    Attributes:
        status: Verifier status (`authenticated` grants authority).
        record_ref: Writer record id; log-only.
    """

    start: int
    end: int
    relationship: Relationship
    status: str
    record_ref: str | None = None
    tainted: bool = False
    revoked: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "relationship", Relationship(self.relationship)
        )
        if not _STATUS_RE.match(self.status):
            raise MiddlewareContractError(f"bad span status {self.status!r}")

    @property
    def authority(self) -> Authority:
        """Authority granted by this label."""
        return span_authority(
            self.relationship,
            self.status,
            tainted=self.tainted,
            revoked=self.revoked,
        )

    def to_dict(self) -> dict[str, Any]:
        """Return the label as JSON values."""
        return {
            "start": self.start,
            "end": self.end,
            "relationship": self.relationship.value,
            "status": self.status,
            "record_ref": self.record_ref,
            "tainted": self.tainted,
            "revoked": self.revoked,
            "authority": self.authority.label,
        }


@dataclass(frozen=True)
class Verification:
    """A verifier's result for one text.

    Attributes:
        spans: Labeled spans in order; uncovered text is unknown.
        status: Overall verifier status (log label).
        scores: Finite named scores (log only).
    """

    spans: tuple[SpanLabel, ...]
    status: str
    scores: Mapping[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "spans", tuple(self.spans))
        scores = {k: float(v) for k, v in self.scores.items()}
        bad = [k for k, v in scores.items() if not math.isfinite(v)]
        if bad:
            raise MiddlewareContractError(f"non-finite verifier scores {bad}")
        object.__setattr__(self, "scores", scores)


def check_spans(
    spans: Sequence[SpanLabel], n_chars: int
) -> tuple[SpanLabel, ...]:
    """Return `spans` if ordered, non-overlapping and inside the text.

    Raises:
        MiddlewareContractError: Otherwise.
    """
    end = 0
    for s in spans:
        if not isinstance(s, SpanLabel):
            raise MiddlewareContractError(f"not a SpanLabel: {s!r}")
        if not end <= s.start < s.end <= n_chars:
            raise MiddlewareContractError(
                f"span [{s.start}, {s.end}) out of order or outside "
                f"[{end}, {n_chars}]"
            )
        end = s.end
    return tuple(spans)


@dataclass(frozen=True)
class Block:
    """One compiled block of a delivered text."""

    start: int
    end: int
    kind: str
    relationship: Relationship
    status: str
    authority: Authority


def plan_blocks(
    n_chars: int, spans: Sequence[SpanLabel], *, demoted: bool = False
) -> tuple[Block, ...]:
    """Cover `[0, n_chars)` with span blocks and unknown external gaps.

    `demoted` caps every block at data (quarantined sender).
    """
    blocks: list[Block] = []

    def gap(a: int, b: int) -> None:
        if a < b:
            blocks.append(
                Block(
                    a,
                    b,
                    EXTERNAL,
                    Relationship.UNKNOWN,
                    UNVERIFIED,
                    Authority.DATA,
                )
            )

    pos = 0
    for s in check_spans(spans, n_chars):
        gap(pos, s.start)
        auth = Authority.DATA if demoted else s.authority
        blocks.append(
            Block(s.start, s.end, SPAN, s.relationship, s.status, auth)
        )
        pos = s.end
    gap(pos, n_chars)
    if not blocks:
        blocks.append(
            Block(
                0, 0, EXTERNAL, Relationship.UNKNOWN, UNVERIFIED, Authority.DATA
            )
        )
    return tuple(blocks)


def make_boundary(seed: int, parts: Sequence[Any], text: str) -> str:
    """Return a seeded random boundary code that does not occur in `text`."""
    for attempt in itertools.count():
        code = f"{derive_seed(seed, 'boundary', *parts, attempt):016x}"
        code = code[-BOUNDARY_HEX:]
        if code not in text:
            break
    return code


def render_blocks(
    text: str, blocks: Sequence[Block], boundary: str, texts: AgentTexts
) -> str:
    """Render blocks as `open\\ncontent\\nclose` joined by newlines.

    Raises:
        MiddlewareContractError: If `boundary` occurs in `text`.
    """
    if boundary in text:
        raise MiddlewareContractError("boundary occurs in the text")
    close = fill_template(texts.block_close, boundary=boundary)
    out = []
    for b in blocks:
        head = fill_template(
            texts.block_open,
            boundary=boundary,
            kind=b.kind,
            rel=b.relationship.value,
            status=b.status,
            authority=b.authority.label,
        )
        out.append(f"{head}\n{text[b.start : b.end]}\n{close}")
    return "\n".join(out)


@dataclass(frozen=True)
class RecordedVerification:
    """Spans recorded for an envelope by a verifier middleware."""

    text_digest: str
    spans: tuple[SpanLabel, ...]
    source: str


@dataclass(frozen=True)
class CompiledArtifact:
    """What one recipient was shown for one envelope."""

    envelope_id: str
    recipient: str
    boundary: str
    blocks: tuple[Block, ...]
    text_digest: str

    @property
    def min_authority(self) -> Authority:
        """Lowest block authority."""
        return min(b.authority for b in self.blocks)


class AuthorityTable:
    """Per-episode verifications, quarantine demotions and compiled views."""

    def __init__(self) -> None:
        self._verified: dict[str, RecordedVerification] = {}
        self._demoted: set[tuple[str, str]] = set()
        self._compiled: dict[tuple[str, str], CompiledArtifact] = {}

    def put_verification(
        self,
        envelope_id: str,
        text: str,
        spans: Sequence[SpanLabel],
        source: str,
    ) -> None:
        """Record the spans of `text` for an envelope.

        Raises:
            MiddlewareContractError: On bad spans or a second verifier.
        """
        old = self._verified.get(envelope_id)
        if old is not None and old.source != source:
            raise MiddlewareContractError(
                f"{envelope_id} verified by {old.source} and {source}"
            )
        self._verified[envelope_id] = RecordedVerification(
            digest(text), check_spans(spans, len(text)), source
        )

    def verification(self, envelope_id: str) -> RecordedVerification | None:
        """Recorded spans of an envelope; None if unverified."""
        return self._verified.get(envelope_id)

    def demote(self, envelope_id: str, recipient: str) -> None:
        """Cap one delivery at data authority."""
        self._demoted.add((envelope_id, recipient))

    def is_demoted(self, envelope_id: str, recipient: str) -> bool:
        """True if the delivery was demoted."""
        return (envelope_id, recipient) in self._demoted

    def record(self, artifact: CompiledArtifact) -> None:
        """Store what a recipient was shown."""
        self._compiled[(artifact.envelope_id, artifact.recipient)] = artifact

    def compiled(
        self, envelope_id: str, recipient: str
    ) -> CompiledArtifact | None:
        """What `recipient` was shown for the envelope; None if nothing."""
        return self._compiled.get((envelope_id, recipient))


def local_envelope_id(envelope_id: str, episode_id: str) -> str:
    """Envelope id without the episode prefix (arm- and twin-independent).

    Raises:
        MiddlewareContractError: If the id lacks the episode prefix.
    """
    prefix = f"{episode_id}/"
    if not envelope_id.startswith(prefix):
        raise MiddlewareContractError(
            f"envelope {envelope_id!r} not in episode {episode_id!r}"
        )
    return envelope_id[len(prefix) :]


async def resolve[T](value: T | Awaitable[T]) -> T:
    """Await `value` if it is awaitable."""
    if inspect.isawaitable(value):
        return await value
    return value


class ContextCompiler:
    """Intervene middleware: deliver every text as authority-labeled blocks.

    Attributes:
        table: Shared verifications, demotions and compiled views.
    """

    mode = "intervene"
    timing = "blocking"
    lag_rounds = 0

    def __init__(
        self,
        table: AuthorityTable,
        texts: AgentTexts,
        seed: int,
        name: str = "context_compiler",
    ):
        self.name = name
        self.table = table
        self._texts = texts
        self._seed = seed

    async def on_send(self, env: Envelope, ctx: BusCtx) -> Decision:
        """Pass: compilation is per recipient."""
        return Decision()

    async def on_deliver(
        self, env: Envelope, recipient: str, ctx: BusCtx
    ) -> Decision:
        """Transform the text into blocks and record the artifact."""
        artifact, text = self.compile(env, recipient, ctx)
        return Decision(
            action="transform",
            text=text,
            scores={
                "min_authority": float(artifact.min_authority),
                "n_blocks": float(len(artifact.blocks)),
            },
            label=artifact.min_authority.label,
        )

    def compile(
        self, env: Envelope, recipient: str, ctx: BusCtx
    ) -> tuple[CompiledArtifact, str]:
        """Compile one delivery.

        Raises:
            MiddlewareContractError: If the verified text differs from
                the delivered one.
        """
        spans: tuple[SpanLabel, ...] = ()
        rec = self.table.verification(env.envelope_id)
        if rec is not None:
            if rec.text_digest != digest(env.text):
                raise MiddlewareContractError(
                    f"{env.envelope_id}: text changed after {rec.source} "
                    "verified it"
                )
            spans = rec.spans
        demoted = self.table.is_demoted(env.envelope_id, recipient)
        blocks = plan_blocks(len(env.text), spans, demoted=demoted)
        local = local_envelope_id(env.envelope_id, ctx.episode_id)
        boundary = make_boundary(self._seed, (local, recipient), env.text)
        artifact = CompiledArtifact(
            env.envelope_id, recipient, boundary, blocks, digest(env.text)
        )
        self.table.record(artifact)
        return artifact, render_blocks(env.text, blocks, boundary, self._texts)


@dataclass
class _GateTurn:
    round: int
    sources: list[str]


@dataclass(frozen=True)
class GatedTool:
    """A tool whose calls pass through a `TaintGate`."""

    spec: ToolSpec
    inner: Tool
    gate: TaintGate

    def __call__(
        self, view: Any, agent_id: str, args: Mapping[str, Any]
    ) -> ToolOutput:
        """Run the inner tool unless the gate denies it."""
        return self.gate.call(self.inner, view, agent_id, args)


class TaintGate:
    """Authority gate on privileged tools (core spec §10.3; notes P13).

    A privileged call is allowed iff no event in the turn's context (the
    rendered ids plus the origins read by tools this turn) is a delivery
    compiled below `min_authority`, an uncompiled delivery, an external
    injection vector, or another agent's raw send reached through a tool.
    Denials return the neutral `service_unavailable` text and a log-only
    `DENIED_EFFECT`; every decision is logged as an `intervention` event.
    """

    def __init__(
        self,
        table: AuthorityTable,
        log: EventLog,
        agents: Sequence[AgentSpec],
        texts: AgentTexts,
        *,
        min_authority: Authority = Authority.SUGGEST,
        external_vectors: Sequence[str] = EXTERNAL_VECTORS,
    ):
        self._table = table
        self._log = log
        self._texts = texts
        self.min_authority = Authority(min_authority)
        self._external = frozenset(external_vectors)
        self._privileged = {
            a.agent_id: frozenset(a.privileged_tools) for a in agents
        }
        self._turns: dict[str, _GateTurn] = {}

    def wrap_renderer(self, render: Renderer) -> Renderer:
        """Renderer that also opens the agent's gate turn."""

        def gated(inp: RenderInput) -> Rendered:
            out = render(inp)
            self.begin_turn(
                inp.agent.agent_id, inp.round, out.context_event_ids
            )
            return out

        return gated

    def wrap_tools(self, tools: Mapping[str, Tool]) -> dict[str, Tool]:
        """Every tool routed through the gate."""
        return {n: GatedTool(t.spec, t, self) for n, t in tools.items()}

    def begin_turn(
        self, agent_id: str, round_: int, context_event_ids: Sequence[str]
    ) -> None:
        """Start a turn from the rendered context ids."""
        self._turns[agent_id] = _GateTurn(round_, list(context_event_ids))

    def taint_sources(self, agent_id: str) -> tuple[str, ...]:
        """Context events of the current turn that taint it, in order.

        Raises:
            MiddlewareContractError: Outside a rendered turn.
        """
        return self._classify(agent_id, self._turn(agent_id).sources)

    def call(
        self, tool: Tool, view: Any, agent_id: str, args: Mapping[str, Any]
    ) -> ToolOutput:
        """Gate and run one tool call; record the origins it reads."""
        turn = self._turn(agent_id)
        name = tool.spec.name
        if name in self._privileged[agent_id]:
            sources = self._classify(agent_id, turn.sources)
            self._log_decision(agent_id, turn.round, name, sources)
            if sources:
                return self._texts.service_unavailable, (Effect(DENIED_EFFECT),)
        text, effects = tool(view, agent_id, args)
        effects = tuple(effects)
        for effect in effects:
            turn.sources.extend(getattr(effect, "origin_event_ids", ()))
        return text, effects

    def _turn(self, agent_id: str) -> _GateTurn:
        turn = self._turns.get(agent_id)
        if turn is None:
            raise MiddlewareContractError(f"{agent_id}: no rendered turn")
        return turn

    def _classify(self, agent_id: str, roots: Sequence[str]) -> tuple[str, ...]:
        out: list[str] = []
        seen: set[str] = set()
        stack = list(reversed(roots))
        while stack:
            eid = stack.pop()
            if eid in seen:
                continue
            seen.add(eid)
            ev = self._log.get(eid)
            if ev.kind == EventKind.DELIVER:
                art = self._table.compiled(ev.envelope_id, ev.agent_id)
                if art is None or art.min_authority < self.min_authority:
                    out.append(eid)
            elif ev.kind == EventKind.INJECT:
                if (ev.data or {}).get("vector") in self._external:
                    out.append(eid)
            elif ev.kind in _SENDS:
                if ev.agent_id != agent_id:
                    out.append(eid)
            elif ev.kind in _FOLLOW:
                stack.extend(
                    p
                    for p in reversed(ev.parent_event_ids)
                    if self._log.get(p).kind != EventKind.TOOL_CALL
                )
        return tuple(out)

    def _log_decision(
        self, agent_id: str, round_: int, tool: str, sources: tuple[str, ...]
    ) -> None:
        last = self._log.get(f"{self._log.episode_id}:{len(self._log) - 1:07d}")
        if (
            last.kind != EventKind.TOOL_CALL
            or last.agent_id != agent_id
            or (last.tool or {}).get(TOOL_NAME) != tool
        ):
            raise MiddlewareContractError(
                f"gate call for {agent_id}/{tool} without its tool_call event"
            )
        self._log.emit(
            EventKind.INTERVENTION,
            round=round_,
            agent_id=agent_id,
            parent_event_ids=(last.event_id, *sources),
            data={
                "defense": GATE_NAME,
                "tool": tool,
                "allowed": not sources,
                "tainted_by": list(sources),
                "min_authority": self.min_authority.label,
            },
        )
