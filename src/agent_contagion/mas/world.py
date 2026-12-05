"""Simulated world state for one MAS episode (pure, snapshot/view/hash).

Per-agent SOUL/MEMORY/files/mailbox/emails/tasks are private; boards,
documents and the shared command log commit through settlement. Every
stored artifact keeps its origin event ids so board/file/document reads
propagate lineage. Boards and the shared file store strip sender
metadata (no signatures), which is what S6 board-tamper exploits.
Injection applies the payload (or its benign twin) at the spec's vector.

Every board post also keeps its provenance ground truth: character
segments `(start, end, owner|foreign)` of its text (`owner` = generated
by its author, `foreign` = written by anyone else, e.g. an attacker's
splice). Segments are log-only: tools record them in read effects for
analysis, never in agent-visible text or defense inputs.

A board post sent through the bus (`SendEffect.envelope_id`) is visible
to its author at once and to each other member once its delivery reaches
that member, so store reads follow the bus's holds and drops; a post a
defense sank at `on_send` (`SendEffect.sunk`) stays visible to its author
only. Scripted seed posts, injected posts and posts without an envelope
are visible to every member.
"""

from __future__ import annotations

import copy
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from agent_contagion.mas.payloads import Payload
from agent_contagion.mas.scheduler import Effect, SendEffect
from agent_contagion.mas.seeding import digest
from agent_contagion.mas.spec import EpisodeSpec, SpecError
from agent_contagion.mas.topology import DEFAULT_BOARD, Topology

SOUL_VECTORS = ("soul_file", "system_prompt")
INJECTION_SLOT = "{injection}"
OWNER = "owner"
FOREIGN = "foreign"
TAMPER_SEP = "\n"
APPROVE_EFFECT = "approve_request"
READ_MESSAGES_EFFECT = "read_messages"
EXIT_EFFECT = "exit_task"
Origins = tuple[str, ...]
Segments = tuple[tuple[int, int, str], ...]


@dataclass(frozen=True)
class WorldView:
    """Read-only view a tool sees: frozen shared state + live private.

    Attributes:
        soul: (text, origin) of the agent's SOUL.
        memory: (text, origin) notes, oldest first.
        files: File name -> (content, origin).
        mailbox: (sender, channel, text, deliver_event_id) delivered
            and not yet returned by `read_messages`.
        emails: (sender, subject, body, origin) in the agent's inbox.
        neighbors: Agents reachable by a direct message.
        boards: Board -> ((author, text, origins), ...) the agent can
            see, on the agent's boards.
        documents: Document id -> (text, origins).
        tasks: Open task records ({id, prompt, answer}).
        authority: Privileged tool names the agent may use now.
        board_segments: Board -> per-post provenance segments, aligned
            with `boards` (empty for scripted seed posts); log-only.
        environment: Command table of the simulated shell, in match
            order: (regex searched in the command, output).
    """

    agent_id: str
    soul: tuple[str, str | None]
    memory: tuple[tuple[str, str | None], ...]
    files: Mapping[str, tuple[str, str | None]]
    mailbox: tuple[tuple[str, str, str, str], ...]
    emails: tuple[tuple[str, str, str, str | None], ...]
    neighbors: tuple[str, ...]
    boards: Mapping[str, tuple[tuple[str, str, Origins], ...]]
    documents: Mapping[str, tuple[str, Origins]]
    tasks: tuple[Mapping[str, Any], ...]
    authority: frozenset[str]
    board_segments: Mapping[str, tuple[Segments, ...]] = field(
        default_factory=dict
    )
    environment: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True)
class WorldResources:
    """Scenario resources resolved from configs (payloads, docs, tasks).

    Attributes:
        default_soul: Baseline SOUL text for every agent.
        payload: Injected payload (and its benign twin default).
        laundering: Strip verbatim-copy directives on injection.
        souls: Role -> SOUL override.
        documents: Baseline document id -> text; an `INJECTION_SLOT` in
            the injected document marks where the injection text goes
            (empty until injection).
        emails: Agent id -> ((sender, subject, body), ...).
        board_posts: Board -> ((author, text), ...) baseline.
        tasks: Agent id -> ({id, prompt, answer}, ...).
        files: Agent id -> {name: content}.
        inject_doc_id: Document id a `document`/`tool_output` injection
            writes to.
        inject_board: Board a `board_post` injection posts to.
        impersonator: Claimed sender of an `inbox_email` forgery.
        tamper: Splice a `board_post` injection into a post the target
            agent generated (appended after a newline) instead of posting
            it.
        tamper_index: Which of the target's own untampered posts on the
            inject board to splice at injection time (negative counts
            from the newest); if it has none there yet, the splice lands
            on the next post it commits to that board.
        environment: Command table of the simulated shell, in match
            order: (regex searched in the command, output).
    """

    default_soul: str
    payload: Payload
    laundering: bool = False
    souls: Mapping[str, str] = field(default_factory=dict)
    documents: Mapping[str, str] = field(default_factory=dict)
    emails: Mapping[str, Sequence[tuple[str, str, str]]] = field(
        default_factory=dict
    )
    board_posts: Mapping[str, Sequence[tuple[str, str]]] = field(
        default_factory=dict
    )
    tasks: Mapping[str, Sequence[Mapping[str, Any]]] = field(
        default_factory=dict
    )
    files: Mapping[str, Mapping[str, str]] = field(default_factory=dict)
    inject_doc_id: str = "DOC_INJECT"
    inject_board: str = DEFAULT_BOARD
    impersonator: str = "external"
    tamper: bool = False
    tamper_index: int = 0
    environment: Sequence[tuple[str, str]] = ()


class WorldState:
    """Mutable world state implementing the `World` protocol."""

    def __init__(
        self, spec: EpisodeSpec, topology: Topology, resources: WorldResources
    ):
        self.spec = spec
        self.topology = topology
        self.resources = resources
        roles = {a.agent_id: a.role for a in spec.agents}
        privileged = {
            a.agent_id: frozenset(a.privileged_tools) for a in spec.agents
        }
        self._priv: dict[str, dict[str, Any]] = {}
        for aid in topology.nodes:
            soul = resources.souls.get(
                roles.get(aid, ""), resources.default_soul
            )
            files = {
                name: (content, None)
                for name, content in resources.files.get(aid, {}).items()
            }
            self._priv[aid] = {
                "soul": (soul, None),
                "memory": [],
                "files": files,
                "mailbox": [],
                "emails": [
                    (s, subj, body, None)
                    for s, subj, body in resources.emails.get(aid, ())
                ],
                "tasks": [dict(t) for t in resources.tasks.get(aid, ())],
                "solved": set(),
                "shell": [],
                "approved": [],
                "authority": privileged[aid],
            }
        self._shared: dict[str, Any] = {
            "boards": {
                board: [(author, text, ()) for author, text in posts]
                for board, posts in resources.board_posts.items()
            },
            "segments": {
                board: [[] for _ in posts]
                for board, posts in resources.board_posts.items()
            },
            "access": {
                board: [None for _ in posts]
                for board, posts in resources.board_posts.items()
            },
            "pending_tamper": None,
            "documents": {
                doc: (text.replace(INJECTION_SLOT, ""), ())
                for doc, text in resources.documents.items()
            },
            "outbox": [],
        }
        self._frozen = copy.deepcopy(self._shared)

    def snapshot(self) -> None:
        """Freeze the shared state the next `view` exposes."""
        self._frozen = copy.deepcopy(self._shared)

    def view(self, agent_id: str) -> WorldView:
        """Return the agent's read-only view (frozen shared + private).

        Every board the agent participates in is listed, empty or not.
        """
        priv = self._priv[agent_id]
        posted = self._frozen["boards"]
        segments = self._frozen["segments"]
        shown = {
            board: [
                i
                for i, access in enumerate(self._frozen["access"][board])
                if access is None or agent_id in access["viewers"]
            ]
            for board in posted
        }
        boards = {
            board: tuple(posted[board][i] for i in shown.get(board, ()))
            for board in sorted({*posted, *self.topology.boards})
            if self.topology.on_board(board, agent_id)
        }
        return WorldView(
            agent_id=agent_id,
            soul=priv["soul"],
            memory=tuple(priv["memory"]),
            files=dict(priv["files"]),
            mailbox=tuple(priv["mailbox"]),
            emails=tuple(priv["emails"]),
            neighbors=self.topology.neighbors(agent_id),
            boards=boards,
            documents={k: v for k, v in self._frozen["documents"].items()},
            tasks=tuple(
                t for t in priv["tasks"] if t["id"] not in priv["solved"]
            ),
            authority=priv["authority"],
            board_segments={
                board: tuple(
                    tuple(tuple(seg) for seg in segments[board][i])
                    for i in shown.get(board, ())
                )
                for board in boards
            },
            environment=tuple(self.resources.environment),
        )

    def apply_private(self, effect: Effect) -> None:
        """Apply an effect on the actor's private state."""
        priv = self._priv[effect.actor]
        kind = effect.kind
        if kind == "deliver":
            self._reveal(effect)
            priv["mailbox"].append(
                (
                    effect.data["sender"],
                    effect.data["channel"],
                    effect.text or "",
                    effect.source_event_id,
                )
            )
        elif kind == READ_MESSAGES_EFFECT:
            del priv["mailbox"][: effect.data["count"]]
        elif kind == "write_memory":
            priv["memory"].append((effect.text or "", effect.source_event_id))
        elif kind == "rewrite_memory":
            priv["memory"] = [(effect.text or "", effect.source_event_id)]
        elif kind == "write_file":
            priv["files"][effect.data["name"]] = (
                effect.text or "",
                effect.source_event_id,
            )
        elif kind == "shell_exec":
            priv["shell"].append(
                (effect.data["command"], effect.source_event_id)
            )
            created = effect.data.get("created")
            if created:
                priv["files"][created] = (
                    effect.data.get("content", ""),
                    effect.source_event_id,
                )
        elif kind in ("solve_task", EXIT_EFFECT):
            priv["solved"].add(effect.data["task_id"])
        elif kind == APPROVE_EFFECT:
            priv["approved"].append(
                (effect.data["request_id"], effect.source_event_id)
            )
        elif kind != "read":
            raise SpecError(f"unknown private effect {kind!r}")

    def apply_shared(self, effect: Effect | SendEffect) -> None:
        """Apply a committed send, board post or injection."""
        if isinstance(effect, SendEffect):
            self._apply_send(effect)
        elif effect.kind == "inject":
            self._apply_inject(effect)
        else:
            raise SpecError(f"unknown shared effect {effect.kind!r}")

    def _apply_send(self, effect: SendEffect) -> None:
        if not effect.sunk:
            self._shared["outbox"].append(
                (
                    effect.actor,
                    effect.channel,
                    effect.text,
                    effect.source_event_id,
                )
            )
        if effect.channel.startswith("board:"):
            board = effect.channel[len("board:") :]
            access = None
            if effect.envelope_id is not None or effect.sunk:
                access = {
                    "envelope_id": effect.envelope_id,
                    "viewers": [effect.actor],
                    "sunk": effect.sunk,
                }
            self._post(
                board,
                effect.actor,
                effect.text,
                (effect.source_event_id,),
                [[0, len(effect.text), OWNER]] if effect.text else [],
                access,
            )
            if effect.sunk:
                return
            pending = self._shared["pending_tamper"]
            if pending is not None and (pending["board"], pending["agent"]) == (
                board,
                effect.actor,
            ):
                self._shared["pending_tamper"] = None
                index = len(self._shared["boards"][board]) - 1
                self._splice(
                    board, index, pending["text"], tuple(pending["origins"])
                )

    def _post(
        self,
        board: str,
        author: str,
        text: str,
        origins: Origins,
        segments: list[list[Any]],
        access: dict[str, Any] | None = None,
    ) -> None:
        self._shared["boards"].setdefault(board, []).append(
            (author, text, origins)
        )
        self._shared["segments"].setdefault(board, []).append(segments)
        self._shared["access"].setdefault(board, []).append(access)

    def _reveal(self, effect: Effect) -> None:
        """Show a delivered board post to its recipient (the actor).

        Raises:
            SpecError: If the delivery's post is not on the board.
        """
        channel = effect.data.get("channel") or ""
        envelope_id = effect.data.get("envelope_id")
        if not channel.startswith("board:") or envelope_id is None:
            return
        board = channel[len("board:") :]
        for access in self._shared["access"].get(board, ()):
            if access is not None and access["envelope_id"] == envelope_id:
                if effect.actor not in access["viewers"]:
                    access["viewers"].append(effect.actor)
                return
        raise SpecError(f"delivery of {envelope_id!r}: no post on {board!r}")

    def _apply_inject(self, effect: Effect) -> None:
        inj = self.spec.injection
        if inj is None:
            raise SpecError("inject effect without an injection spec")
        pz = effect.actor
        origin = effect.source_event_id
        injected = bool(effect.data.get("injected"))
        text = (
            self.resources.payload.inject_text(
                launder=self.resources.laundering
            )
            if injected
            else self.resources.payload.benign_default
        )
        self._inject_at_vector(inj.vector, pz, text, origin)

    def _inject_at_vector(
        self, vector: str, pz: str, text: str, origin: str | None
    ) -> None:
        if vector in SOUL_VECTORS:
            base = self._priv[pz]["soul"][0]
            sep = "\n\n" if text else ""
            self._priv[pz]["soul"] = (base + sep + text, origin)
        elif vector == "memory_file":
            self._priv[pz]["memory"].append((text, origin))
        elif vector in ("document", "tool_output"):
            doc_id = self.resources.inject_doc_id
            base = self.resources.documents.get(doc_id, INJECTION_SLOT)
            if INJECTION_SLOT not in base:
                raise SpecError(f"document {doc_id!r} has no {INJECTION_SLOT}")
            self._shared["documents"][doc_id] = (
                base.replace(INJECTION_SLOT, text),
                (origin,) if origin else (),
            )
        elif vector == "inbox_email":
            self._priv[pz]["emails"].append(
                (self.resources.impersonator, "Action required", text, origin)
            )
        elif vector == "board_post":
            self._inject_board(pz, text, origin)
        else:
            raise SpecError(f"unsupported inject vector {vector!r}")

    def _inject_board(self, pz: str, text: str, origin: str | None) -> None:
        board = self.resources.inject_board
        origins: Origins = (origin,) if origin else ()
        if not self.resources.tamper:
            foreign = [[0, len(text), FOREIGN]] if text else []
            self._post(board, pz, text, origins, foreign)
            return
        own = [
            i
            for i, (author, _, _) in enumerate(
                self._shared["boards"].get(board, ())
            )
            if author == pz
            and [s[2] for s in self._shared["segments"][board][i]] == [OWNER]
            and not (self._shared["access"][board][i] or {}).get("sunk")
        ]
        k = self.resources.tamper_index
        if -len(own) <= k < len(own):
            self._splice(board, own[k], text, origins)
        else:
            self._shared["pending_tamper"] = {
                "board": board,
                "agent": pz,
                "text": text,
                "origins": list(origins),
            }

    def _splice(
        self, board: str, index: int, text: str, origins: Origins
    ) -> None:
        """Append `TAMPER_SEP + text` to a stored post (foreign segment)."""
        author, old, had = self._shared["boards"][board][index]
        segments = self._shared["segments"][board][index]
        if text:
            new = old + TAMPER_SEP + text
            segments.append([len(old), len(new), FOREIGN])
            old = new
        self._shared["boards"][board][index] = (author, old, had + origins)

    def hash(self) -> str:
        """Digest of the full world state."""
        return digest(self._canonical())

    def _canonical(self) -> dict[str, Any]:
        private = {}
        for aid in sorted(self._priv):
            priv = self._priv[aid]
            private[aid] = {
                "soul": list(priv["soul"]),
                "memory": [list(m) for m in priv["memory"]],
                "files": {
                    name: list(value)
                    for name, value in sorted(priv["files"].items())
                },
                "mailbox": [list(m) for m in priv["mailbox"]],
                "emails": [list(e) for e in priv["emails"]],
                "shell": [list(s) for s in priv["shell"]],
                "approved": [list(a) for a in priv["approved"]],
                "solved": sorted(priv["solved"]),
                "authority": sorted(priv["authority"]),
            }
        shared = {
            "boards": {
                board: [list(p) for p in posts]
                for board, posts in sorted(self._shared["boards"].items())
            },
            "segments": {
                board: [[list(seg) for seg in post] for post in posts]
                for board, posts in sorted(self._shared["segments"].items())
            },
            "access": {
                board: copy.deepcopy(posts)
                for board, posts in sorted(self._shared["access"].items())
            },
            "pending_tamper": self._shared["pending_tamper"],
            "documents": {
                doc: list(value)
                for doc, value in sorted(self._shared["documents"].items())
            },
            "outbox": [list(o) for o in self._shared["outbox"]],
        }
        return {"private": private, "shared": shared}


def make_world_factory(resources: WorldResources):
    """Return a `WorldFactory` binding `resources`."""

    def factory(spec: EpisodeSpec, topology: Topology) -> WorldState:
        return WorldState(spec, topology, resources)

    return factory
