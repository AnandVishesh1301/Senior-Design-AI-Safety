"""Episode event records, lineage propagation and the single-writer log.

One flat record type mirrors the event-table columns; `kind` selects which
columns are required. Struct keys use OpenTelemetry GenAI attribute names;
bus-specific keys use the `mas.` prefix.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Protocol

from senior_design_ai_safety.mas.seeding import canonical_json

WORKFLOW_NAME = "mas_episode"

REQ_MODEL = "gen_ai.request.model"
REQ_SEED = "gen_ai.request.seed"
REQ_TEMPERATURE = "gen_ai.request.temperature"
REQ_TOP_P = "gen_ai.request.top_p"
REQ_TOP_K = "gen_ai.request.top_k"
REQ_MAX_TOKENS = "gen_ai.request.max_tokens"
RESP_ID = "gen_ai.response.id"
RESP_FINISH = "gen_ai.response.finish_reasons"
USAGE_IN = "gen_ai.usage.input_tokens"
USAGE_OUT = "gen_ai.usage.output_tokens"
TOOL_NAME = "gen_ai.tool.name"
TOOL_CALL_ID = "gen_ai.tool.call.id"
TOOL_ARGS = "gen_ai.tool.call.arguments"
EVAL_NAME = "gen_ai.evaluation.name"
EVAL_SCORE = "gen_ai.evaluation.score.value"
EVAL_LABEL = "gen_ai.evaluation.score.label"
EVAL_EXPLANATION = "gen_ai.evaluation.explanation"


class EventKind(StrEnum):
    """Event kinds of the episode log."""

    EPISODE_START = "episode_start"
    INJECT = "inject"
    ROUND_START = "round_start"
    DELIVER = "deliver"
    GENERATION = "generation"
    TOOL_CALL = "tool_call"
    TOOL_RESULT = "tool_result"
    MESSAGE_SEND = "message_send"
    MIDDLEWARE_VERDICT = "middleware_verdict"
    MEMORY_WRITE = "memory_write"
    BOARD_POST = "board_post"
    BOARD_READ = "board_read"
    CONTEXT_TRUNCATE = "context_truncate"
    INTERVENTION = "intervention"
    SERVER_STATS = "server_stats"
    ROUND_END = "round_end"
    EPISODE_END = "episode_end"
    LABEL = "label"


OPERATION_BY_KIND = {
    EventKind.EPISODE_START: "invoke_workflow",
    EventKind.EPISODE_END: "invoke_workflow",
    EventKind.GENERATION: "chat",
    EventKind.TOOL_CALL: "execute_tool",
    EventKind.TOOL_RESULT: "execute_tool",
    EventKind.MEMORY_WRITE: "create_memory",
    EventKind.BOARD_READ: "search_memory",
}

_ENVELOPE = ("round", "agent_id", "envelope_id", "sender", "channel", "text")
REQUIRED_FIELDS: Mapping[EventKind, tuple[str, ...]] = {
    EventKind.EPISODE_START: ("data", "world_hash"),
    EventKind.INJECT: ("round", "agent_id", "data"),
    EventKind.ROUND_START: ("round",),
    EventKind.DELIVER: _ENVELOPE,
    EventKind.GENERATION: ("round", "loop", "agent_id", "request", "response"),
    EventKind.TOOL_CALL: ("round", "agent_id", "tool"),
    EventKind.TOOL_RESULT: ("round", "agent_id", "tool", "text"),
    EventKind.MESSAGE_SEND: _ENVELOPE,
    EventKind.MIDDLEWARE_VERDICT: ("round", "envelope_id", "verdict"),
    EventKind.MEMORY_WRITE: ("round", "agent_id", "data"),
    EventKind.BOARD_POST: _ENVELOPE,
    EventKind.BOARD_READ: ("round", "agent_id", "data"),
    EventKind.CONTEXT_TRUNCATE: ("round", "agent_id", "data"),
    EventKind.INTERVENTION: ("data",),
    EventKind.SERVER_STATS: ("data",),
    EventKind.ROUND_END: ("round", "world_hash"),
    EventKind.EPISODE_END: ("data", "world_hash"),
    EventKind.LABEL: ("labels",),
}

_STRUCTS = ("request", "response", "token_ref", "tool", "verdict", "labels")
_TUPLES = ("parent_event_ids", "context_event_ids", "recipients")


class EventLogError(RuntimeError):
    """Raised when an event breaks the log contract."""


def token_ids_sha256(ids: Sequence[int]) -> str:
    """Hex sha256 of the canonical JSON list of token ids."""
    return hashlib.sha256(canonical_json(list(ids)).encode()).hexdigest()


@dataclass(frozen=True)
class TokenRecord:
    """Server-side token ids of one generation (heavy store only)."""

    prompt_token_ids: tuple[int, ...]
    output_token_ids: tuple[int, ...]

    def ref(self) -> dict[str, Any]:
        """Light pointer: hashes and lengths."""
        return {
            "prompt_ids_sha256": token_ids_sha256(self.prompt_token_ids),
            "output_ids_sha256": token_ids_sha256(self.output_token_ids),
            "n_prompt": len(self.prompt_token_ids),
            "n_output": len(self.output_token_ids),
        }


@dataclass(frozen=True)
class Event:
    """One row of the episode event table.

    Attributes:
        event_id: `{episode_id}:{seq:07d}`.
        seq: Per-episode order assigned by the single writer.
        kind: Event kind.
        conversation_id: `gen_ai.conversation.id`
            (`{episode_id}/{agent_id}`).
        operation: `gen_ai.operation.name`.
        parent_event_ids: Provenance edges.
        context_event_ids: Generations only: ordered ids rendered into
            the prompt.
        lineage: Ground-truth seed ids reaching this event.
        request: Generation request (OTel `gen_ai.request.*` keys).
        response: Generation response (OTel `gen_ai.response.*`,
            `gen_ai.usage.*` keys).
        token_ref: Token-id hashes and lengths.
        tool: Tool call or result (OTel `gen_ai.tool.*` keys).
        verdict: Middleware decision (OTel `gen_ai.evaluation.*` keys).
        labels: Post-hoc labels.
        data: Kind-specific extras.
        wall_ts: Wall clock for overhead only; None without a clock.
    """

    event_id: str
    seq: int
    episode_id: str
    pair_key: str
    arm: str
    injected: bool
    kind: EventKind
    round: int | None = None
    loop: int | None = None
    agent_id: str | None = None
    conversation_id: str | None = None
    operation: str | None = None
    parent_event_ids: tuple[str, ...] = ()
    context_event_ids: tuple[str, ...] = ()
    lineage: frozenset[str] = frozenset()
    envelope_id: str | None = None
    sender: str | None = None
    recipients: tuple[str, ...] = ()
    channel: str | None = None
    text: str | None = None
    request: Mapping[str, Any] | None = None
    response: Mapping[str, Any] | None = None
    token_ref: Mapping[str, Any] | None = None
    tool: Mapping[str, Any] | None = None
    verdict: Mapping[str, Any] | None = None
    labels: Mapping[str, Any] | None = None
    world_hash: str | None = None
    data: Mapping[str, Any] | None = None
    wall_ts: float | None = None

    def to_dict(self) -> dict[str, Any]:
        """Return the row as JSON values (lineage sorted)."""
        out = {}
        for f in dataclasses.fields(self):
            value = getattr(self, f.name)
            if f.name in _TUPLES:
                value = list(value)
            elif f.name == "lineage":
                value = sorted(value)
            elif f.name == "kind":
                value = str(value)
            out[f.name] = value
        return out

    def to_json(self) -> str:
        """Canonical JSON line of the row."""
        return canonical_json(self.to_dict())

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Event:
        """Inverse of `to_dict`.

        Raises:
            EventLogError: On unknown keys.
        """
        known = {f.name for f in dataclasses.fields(cls)}
        unknown = set(data) - known
        if unknown:
            raise EventLogError(f"unknown event keys {sorted(unknown)}")
        d = dict(data)
        for name in _TUPLES:
            d[name] = tuple(d.get(name) or ())
        d["lineage"] = frozenset(d.get("lineage") or ())
        d["kind"] = EventKind(d["kind"])
        return cls(**d)

    def otel_attributes(self) -> dict[str, Any]:
        """Flat OTel-style attributes (`gen_ai.*`, then `mas.*`)."""
        attrs: dict[str, Any] = {
            "gen_ai.workflow.name": WORKFLOW_NAME,
            "gen_ai.agent.id": self.agent_id,
            "gen_ai.agent.name": self.agent_id,
            "gen_ai.conversation.id": self.conversation_id,
            "gen_ai.operation.name": self.operation,
            "mas.event_id": self.event_id,
            "mas.kind": str(self.kind),
            "mas.episode_id": self.episode_id,
            "mas.round": self.round,
        }
        for name in ("request", "response", "tool", "verdict"):
            attrs.update(getattr(self, name) or {})
        return {k: v for k, v in attrs.items() if v is not None}


def union_lineage(events: Iterable[Event]) -> frozenset[str]:
    """Union of the lineage of `events`."""
    out: set[str] = set()
    for event in events:
        out |= event.lineage
    return frozenset(out)


class EventSink(Protocol):
    """Destination of logged events (JSONL/Parquet writers live in IO)."""

    def write(self, event: Event, tokens: TokenRecord | None) -> None:
        """Persist one event and its token ids."""

    def flush(self) -> None:
        """Make written events durable (called at round and episode end)."""


def _json_struct(value: Mapping[str, Any] | None, name: str) -> Any:
    if value is None:
        return None
    try:
        return json.loads(canonical_json(dict(value)))
    except (TypeError, ValueError) as err:
        raise EventLogError(f"event {name} is not JSON: {err}") from err


class EventLog:
    """Append-only, single-writer log of one episode.

    Assigns `seq` in emit order, checks provenance references, propagates
    lineage, and forwards every event to the sinks.

    Attributes:
        episode_id: Episode of every event.
        clock: Wall-clock source for `wall_ts` and middleware latency;
            None keeps the log free of timing values.
    """

    def __init__(
        self,
        episode_id: str,
        pair_key: str,
        arm: str,
        injected: bool,
        sinks: Sequence[EventSink] = (),
        clock: Callable[[], float] | None = None,
    ):
        self.episode_id = episode_id
        self._header = {
            "episode_id": episode_id,
            "pair_key": pair_key,
            "arm": arm,
            "injected": injected,
        }
        self._sinks = tuple(sinks)
        self.clock = clock
        self._events: list[Event] = []
        self._by_id: dict[str, Event] = {}

    def __len__(self) -> int:
        return len(self._events)

    @property
    def events(self) -> tuple[Event, ...]:
        """Events in seq order."""
        return tuple(self._events)

    def get(self, event_id: str) -> Event:
        """Return the event with `event_id`.

        Raises:
            EventLogError: If no such event was logged.
        """
        try:
            return self._by_id[event_id]
        except KeyError as err:
            raise EventLogError(f"unknown event id {event_id!r}") from err

    def lineage_of(self, event_ids: Iterable[str]) -> frozenset[str]:
        """Union of the lineage of logged events."""
        return union_lineage(self.get(i) for i in event_ids)

    def emit(
        self,
        kind: EventKind,
        *,
        parent_event_ids: Sequence[str] = (),
        context_event_ids: Sequence[str] = (),
        lineage: Iterable[str] = (),
        recipients: Sequence[str] = (),
        tokens: TokenRecord | None = None,
        **fields: Any,
    ) -> Event:
        """Append one event.

        Lineage = explicit `lineage` plus the union over
        `context_event_ids` (generations) or `parent_event_ids` (all
        other kinds).

        Raises:
            EventLogError: On unknown references, missing required
                fields or non-JSON structs.
        """
        kind = EventKind(kind)
        parents = tuple(dict.fromkeys(parent_event_ids))
        context = tuple(context_event_ids)
        inherited = self.lineage_of(parents)
        if kind == EventKind.GENERATION:
            inherited = self.lineage_of(context)
        lineage = frozenset(lineage) | inherited
        for name in _STRUCTS + ("data",):
            fields[name] = _json_struct(fields.get(name), name)
        if tokens is not None:
            fields["token_ref"] = tokens.ref()
        seq = len(self._events)
        agent_id = fields.get("agent_id")
        event = Event(
            event_id=f"{self.episode_id}:{seq:07d}",
            seq=seq,
            kind=kind,
            conversation_id=(
                f"{self.episode_id}/{agent_id}" if agent_id else None
            ),
            operation=OPERATION_BY_KIND.get(kind),
            parent_event_ids=parents,
            context_event_ids=context,
            lineage=lineage,
            recipients=tuple(recipients),
            wall_ts=self.clock() if self.clock else None,
            **self._header,
            **fields,
        )
        missing = [
            n for n in REQUIRED_FIELDS[kind] if getattr(event, n) is None
        ]
        if missing:
            raise EventLogError(f"{kind} event missing {missing}")
        self._events.append(event)
        self._by_id[event.event_id] = event
        for sink in self._sinks:
            sink.write(event, tokens)
        if kind in (EventKind.ROUND_END, EventKind.EPISODE_END):
            self.flush()
        return event

    def flush(self) -> None:
        """Flush every sink."""
        for sink in self._sinks:
            sink.flush()
