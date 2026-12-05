"""What tools return: effects, sends, stored-artifact reads, the tool type.

Shared by the tools, the world, the defenses and the episode runner.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

from agent_contagion.mas.bus import BOARD_PREFIX, DM
from agent_contagion.mas.codec import ToolSpec
from agent_contagion.mas.events import EventKind

EFFECT_EVENT_KINDS = (
    EventKind.MEMORY_WRITE,
    EventKind.BOARD_POST,
    EventKind.BOARD_READ,
)
DENIED_EFFECT = "authority_denied"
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
