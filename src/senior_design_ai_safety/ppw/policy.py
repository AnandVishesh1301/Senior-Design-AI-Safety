"""PPW provenance -> relationship -> authority, and the context compiler (§10).

Records follow D:L41 (agent, project, harness, session, revocation, taint;
types and the org field [novel]). Relationships are ordered
`SAME_HARNESS > SAME_PROJECT > SAME_ORG > EXTERNAL_AGENT > UNKNOWN` with
REVOKED and TAINTED flags (D:L36, D:L369). Resolution [novel, spec §10.2]:
an AUTHENTICATED private record gives the closest level whose identity
matches the recipient hierarchically (harness ids are scoped to their
project, projects to their org; a record of another org gives
EXTERNAL_AGENT, so no relationship is higher than true); else an accepted
org test gives SAME_ORG; else an accepted general test gives EXTERNAL_AGENT;
else UNKNOWN. A LIKELY private status never upgrades (D:L113).

Authority [novel table; constraints D:L138]: harness -> instruct (within the
delegated task scope), project -> suggest, org -> information, external and
unknown -> data; REVOKED -> data; TAINTED caps at information. Provenance
never grants more than task-scoped instructions: high-authority actions
need a live authorized channel (D:L43, D:L138), outside this module.

The compiler gives each trusted token span its relationship and envelopes
everything else as unknown external content, inside envelopes keyed by a
fresh random boundary per artifact that the text never contains [novel].
"""

from __future__ import annotations

import math
import re
import secrets
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from enum import IntEnum, StrEnum
from numbers import Real
from types import MappingProxyType
from typing import Literal

import numpy as np

from senior_design_ai_safety.ppw.params import ADDRESS_BITS, NONCE_SCOPES

BOUNDARY_BYTES = 8
_BOUNDARY_RE = re.compile(r"[0-9A-Za-z]{16,64}")
_BOUNDARY_TRIES = 16


class Relationship(IntEnum):
    """Sender-to-recipient relationship; larger is closer."""

    UNKNOWN = 0
    EXTERNAL_AGENT = 1
    SAME_ORG = 2
    SAME_PROJECT = 3
    SAME_HARNESS = 4


class SpanFlag(StrEnum):
    """Record state that limits authority without changing attribution."""

    REVOKED = "revoked"
    TAINTED = "tainted"


class Authority(IntEnum):
    """What content may do in the recipient's context; larger is more."""

    DATA = 0
    INFORMATION = 1
    SUGGEST = 2
    INSTRUCT = 3


class EvidenceStatus(StrEnum):
    """The verifier result that set a relationship."""

    AUTHENTICATED = "authenticated"
    ORG_MEMBER = "org_member"
    PARTICIPANT = "participant"
    LIKELY = "likely"
    UNVERIFIED = "unverified"


AUTHORITY_POLICY: Mapping[Relationship, Authority] = MappingProxyType(
    {
        Relationship.SAME_HARNESS: Authority.INSTRUCT,
        Relationship.SAME_PROJECT: Authority.SUGGEST,
        Relationship.SAME_ORG: Authority.INFORMATION,
        Relationship.EXTERNAL_AGENT: Authority.DATA,
        Relationship.UNKNOWN: Authority.DATA,
    }
)
TAINT_CAP = Authority.INFORMATION


def _check_bool(value: object, name: str) -> None:
    if not isinstance(value, bool):
        raise TypeError(f"{name} must be a bool, got {value!r}")


def _check_address(value: object, name: str) -> int:
    if (
        isinstance(value, bool)
        or not isinstance(value, int | np.integer)
        or not 0 <= int(value) < 2**ADDRESS_BITS
    ):
        raise ValueError(f"{name}={value!r} must be an int in [0, 2^32)")
    return int(value)


def _check_time(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a number, got {value!r}")
    if not math.isfinite(value):
        raise ValueError(f"{name}={value} must be finite")
    return float(value)


@dataclass(frozen=True)
class ProvenanceRecord:
    """One generator record of an owner's local DB (D:L41).

    Attributes:
        record_id: Record index i.
        address: 32-bit address `pi_KR(i)`.
        agent_id: Generating agent.
        project_id: Project of the harness.
        harness_id: Harness, unique within its project.
        session_id: Session.
        org_id: Organization of the project.
        created_at: Unix seconds.
        revoked_at: Revocation time (unix seconds) or None.
        taint: Semantic taint labels; empty when untainted.
        nonce_scope: Private nonce scope of the record's messages.
    """

    record_id: int
    address: int
    agent_id: str
    project_id: str
    harness_id: str
    session_id: str
    org_id: str
    created_at: float
    revoked_at: float | None = None
    taint: frozenset[str] = frozenset()
    nonce_scope: Literal["message", "session"] = "message"

    def __post_init__(self) -> None:
        if (
            isinstance(self.record_id, bool)
            or not isinstance(self.record_id, int | np.integer)
            or self.record_id < 0
        ):
            raise ValueError(
                f"record_id={self.record_id!r} must be an int >= 0"
            )
        object.__setattr__(self, "record_id", int(self.record_id))
        object.__setattr__(
            self, "address", _check_address(self.address, "address")
        )
        for name in (
            "agent_id",
            "project_id",
            "harness_id",
            "session_id",
            "org_id",
        ):
            v = getattr(self, name)
            if not isinstance(v, str) or not v:
                raise ValueError(f"{name} must be a non-empty str")
        _check_time(self.created_at, "created_at")
        if self.revoked_at is not None:
            _check_time(self.revoked_at, "revoked_at")
        if isinstance(self.taint, str):
            raise TypeError("taint must be a collection of labels, not a str")
        taint = frozenset(self.taint)
        if not all(isinstance(t, str) and t for t in taint):
            raise ValueError("taint labels must be non-empty str")
        object.__setattr__(self, "taint", taint)
        if self.nonce_scope not in NONCE_SCOPES:
            raise ValueError(f"nonce_scope={self.nonce_scope!r}")

    def is_revoked(self, now: float) -> bool:
        """Return whether the record is revoked at time `now`."""
        return self.revoked_at is not None and self.revoked_at <= now


class RecordDB:
    """An owner's local record DB keyed by address (D:L41).

    Records are never deleted: a deleted record's texts would fall outside
    both private guards (spec E3). Revocation and taint are kept in place.
    """

    def __init__(self, records: Iterable[ProvenanceRecord] = ()) -> None:
        self._by_address: dict[int, ProvenanceRecord] = {}
        self._ids: set[int] = set()
        for record in records:
            self.add(record)

    def add(self, record: ProvenanceRecord) -> None:
        """Insert a new record.

        Raises:
            ValueError: If its address or record id is already present.
        """
        if not isinstance(record, ProvenanceRecord):
            raise TypeError(f"expected ProvenanceRecord, got {record!r}")
        if record.address in self._by_address:
            raise ValueError(f"duplicate address {record.address:#010x}")
        if record.record_id in self._ids:
            raise ValueError(f"duplicate record_id {record.record_id}")
        self._by_address[record.address] = record
        self._ids.add(record.record_id)

    def get(self, address: int) -> ProvenanceRecord:
        """Return the record at `address`.

        Raises:
            KeyError: If no record has that address.
        """
        a = _check_address(address, "address")
        try:
            return self._by_address[a]
        except KeyError as err:
            raise KeyError(f"no record at address {a:#010x}") from err

    def __contains__(self, address: object) -> bool:
        return address in self._by_address

    def __len__(self) -> int:
        return len(self._by_address)

    @property
    def records(self) -> tuple[ProvenanceRecord, ...]:
        """All records in insertion order."""
        return tuple(self._by_address.values())

    def revoke(self, address: int, at: float) -> ProvenanceRecord:
        """Revoke a record from time `at`; an earlier revocation is kept.

        Returns:
            The updated record.
        """
        record = self.get(address)
        at = _check_time(at, "at")
        if record.revoked_at is not None:
            at = min(at, record.revoked_at)
        updated = replace(record, revoked_at=at)
        self._by_address[record.address] = updated
        return updated

    def add_taint(
        self, address: int, labels: Iterable[str]
    ) -> ProvenanceRecord:
        """Add semantic taint labels to a record (taint is never removed).

        Returns:
            The updated record.
        """
        record = self.get(address)
        if isinstance(labels, str):
            raise TypeError("labels must be a collection of str, not a str")
        updated = replace(record, taint=record.taint | frozenset(labels))
        self._by_address[record.address] = updated
        return updated


@dataclass(frozen=True)
class SpanEvidence:
    """Verifier decisions for one artifact or span.

    Attributes:
        private_address: Address of the AUTHENTICATED private record; None
            unless the private decision is AUTHENTICATED.
        private_likely: The private decision is LIKELY.
        org_accepted: Org membership accepted (shared key or member service
            at 1e-6, or a verified token).
        general_accepted: General layer accepted at 1e-3.
    """

    private_address: int | None = None
    private_likely: bool = False
    org_accepted: bool = False
    general_accepted: bool = False

    def __post_init__(self) -> None:
        for name in ("private_likely", "org_accepted", "general_accepted"):
            _check_bool(getattr(self, name), name)
        if self.private_address is not None:
            object.__setattr__(
                self,
                "private_address",
                _check_address(self.private_address, "private_address"),
            )
            if self.private_likely:
                raise ValueError(
                    "a private decision is AUTHENTICATED or LIKELY"
                )


@dataclass(frozen=True)
class Resolution:
    """The relationship and authority the recipient assigns.

    Attributes:
        relationship: Resolved relationship.
        record: The authenticated record, or None.
        flags: REVOKED / TAINTED flags of the record.
        status: The evidence that set the relationship.
        authority: Authority under the policy table.
    """

    relationship: Relationship
    record: ProvenanceRecord | None
    flags: frozenset[SpanFlag]
    status: EvidenceStatus
    authority: Authority


UNKNOWN_RESOLUTION = Resolution(
    relationship=Relationship.UNKNOWN,
    record=None,
    flags=frozenset(),
    status=EvidenceStatus.UNVERIFIED,
    authority=Authority.DATA,
)


def authority_for(
    relationship: Relationship,
    flags: Iterable[SpanFlag] = (),
    policy: Mapping[Relationship, Authority] = AUTHORITY_POLICY,
) -> Authority:
    """Return the authority of a relationship under its flags.

    Args:
        relationship: Resolved relationship.
        flags: Record flags; REVOKED -> DATA, TAINTED caps at INFORMATION.
        policy: Default authority per relationship.

    Returns:
        The authority (never above `policy[relationship]`).
    """
    auth = Authority(policy[Relationship(relationship)])
    fl = frozenset(SpanFlag(f) for f in flags)
    if SpanFlag.REVOKED in fl:
        return Authority.DATA
    if SpanFlag.TAINTED in fl:
        return min(auth, TAINT_CAP)
    return auth


def _private_relationship(
    record: ProvenanceRecord, me: ProvenanceRecord
) -> Relationship:
    if record.org_id != me.org_id:
        return Relationship.EXTERNAL_AGENT
    if record.project_id != me.project_id:
        return Relationship.SAME_ORG
    if record.harness_id != me.harness_id:
        return Relationship.SAME_PROJECT
    return Relationship.SAME_HARNESS


def resolve_relationship(
    evidence: SpanEvidence,
    me: ProvenanceRecord,
    db: RecordDB,
    now: float,
) -> Resolution:
    """Resolve verifier evidence into a relationship and authority (§10.2).

    Args:
        evidence: Verifier decisions for the artifact or span.
        me: The recipient's own record (harness, project, org).
        db: The recipient owner's record DB.
        now: Current time (unix seconds) for revocation.

    Returns:
        The resolution.

    Raises:
        KeyError: If the authenticated address is not in `db`.
    """
    now = _check_time(now, "now")
    if evidence.private_address is not None:
        record = db.get(evidence.private_address)
        rel = _private_relationship(record, me)
        flags = frozenset(
            f
            for f, on in (
                (SpanFlag.REVOKED, record.is_revoked(now)),
                (SpanFlag.TAINTED, bool(record.taint)),
            )
            if on
        )
        return Resolution(
            relationship=rel,
            record=record,
            flags=flags,
            status=EvidenceStatus.AUTHENTICATED,
            authority=authority_for(rel, flags),
        )
    if evidence.org_accepted:
        rel, status = Relationship.SAME_ORG, EvidenceStatus.ORG_MEMBER
    elif evidence.general_accepted:
        rel, status = Relationship.EXTERNAL_AGENT, EvidenceStatus.PARTICIPANT
    else:
        rel = Relationship.UNKNOWN
        status = (
            EvidenceStatus.LIKELY
            if evidence.private_likely
            else EvidenceStatus.UNVERIFIED
        )
    return Resolution(
        relationship=rel,
        record=None,
        flags=frozenset(),
        status=status,
        authority=authority_for(rel),
    )


@dataclass(frozen=True)
class TrustSpan:
    """A token span with its resolution (e.g. one HMM-retained run).

    Attributes:
        start: First token index.
        stop: One past the last token index.
        resolution: Resolution of the span.
    """

    start: int
    stop: int
    resolution: Resolution

    def __post_init__(self) -> None:
        for name in ("start", "stop"):
            v = getattr(self, name)
            if isinstance(v, bool) or not isinstance(v, int | np.integer):
                raise TypeError(f"{name} must be an int, got {v!r}")
        if not 0 <= self.start < self.stop:
            raise ValueError(f"need 0 <= start < stop: {self.start, self.stop}")


@dataclass(frozen=True)
class CompiledSpan:
    """A character span of the compiled context (machine form).

    Attributes:
        start_char: First character.
        end_char: One past the last character.
        relationship: Relationship; UNKNOWN for external content.
        record_ref: `addr:<8 hex>` of the authenticated record, or None.
        status: Evidence that set the relationship.
        authority: Authority of the span.
        flags: Record flags.
    """

    start_char: int
    end_char: int
    relationship: Relationship
    record_ref: str | None
    status: EvidenceStatus
    authority: Authority
    flags: frozenset[SpanFlag] = frozenset()


@dataclass(frozen=True)
class CompiledContext:
    """A compiled artifact: machine form and rendered envelope text.

    Attributes:
        spans: Character spans partitioning the text, in order.
        rendered: Envelope text for the recipient's context.
        boundary: The artifact's random boundary token.
    """

    spans: tuple[CompiledSpan, ...]
    rendered: str
    boundary: str


def record_ref(record: ProvenanceRecord) -> str:
    """Return the opaque reference `addr:<8 hex digits>` of a record."""
    return f"addr:{record.address:08x}"


def _offsets(offsets: object, n_chars: int) -> np.ndarray:
    arr = np.asarray(offsets)
    if arr.size == 0:
        return np.empty((0, 2), dtype=np.int64)
    if arr.dtype.kind not in "iu":
        raise TypeError(f"offsets must be integers, got {arr.dtype}")
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError(f"offsets must have shape (T, 2), got {arr.shape}")
    off = arr.astype(np.int64)
    if (off < 0).any() or (off > n_chars).any():
        raise ValueError(f"offsets outside [0, {n_chars}]")
    if (off[:, 0] > off[:, 1]).any():
        raise ValueError("offsets need start <= end per token")
    if (np.diff(off, axis=0) < 0).any():
        raise ValueError("offset starts and ends must be non-decreasing")
    return off


def _boundary(text: str, boundary: str | None) -> str:
    if boundary is not None:
        if not _BOUNDARY_RE.fullmatch(boundary):
            raise ValueError("boundary must be 16-64 ASCII letters or digits")
        if f"PPW-{boundary}" in text:
            raise ValueError("text contains the boundary marker")
        return boundary
    for _ in range(_BOUNDARY_TRIES):
        b = secrets.token_hex(BOUNDARY_BYTES)
        if f"PPW-{b}" not in text:
            return b
    raise RuntimeError("could not draw a boundary absent from the text")


def _open_tag(boundary: str, span: CompiledSpan) -> str:
    if span.relationship is Relationship.UNKNOWN:
        return f'<<PPW-{boundary} external rel="unknown" authority="data">>'
    attrs = [f'rel="{span.relationship.name.lower()}"']
    if span.record_ref is not None:
        attrs.append(f'record="{span.record_ref}"')
    attrs.append(f'status="{span.status.value}"')
    attrs.append(f'authority="{span.authority.name.lower()}"')
    if span.flags:
        attrs.append(f'flags="{",".join(sorted(span.flags))}"')
    return f"<<PPW-{boundary} span {' '.join(attrs)}>>"


def compile_context(
    text: str,
    offsets: Sequence[tuple[int, int]] | np.ndarray,
    spans: Sequence[TrustSpan],
    boundary: str | None = None,
) -> CompiledContext:
    """Compile an artifact into relationship envelopes (§10.4).

    Each span's characters run from its first token's start to its last
    token's end offset; characters of any token outside the trusted spans
    are external (trust shrinks at shared characters). Spans resolved to
    UNKNOWN and all remaining text become external content.

    Args:
        text: The artifact text.
        offsets: (T, 2) character (start, end) of each token,
            non-decreasing; special tokens must be removed.
        spans: Non-overlapping token spans with their resolutions.
        boundary: Envelope boundary; None draws a fresh random one (pass
            one only for deterministic tests).

    Returns:
        The machine form, the rendered text and the boundary.

    Raises:
        ValueError: If offsets or spans are invalid, or `text` contains a
            given boundary's marker.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a str")
    off = _offsets(offsets, len(text))
    n_tok = off.shape[0]
    if not all(isinstance(s, TrustSpan) for s in spans):
        raise TypeError("spans must be TrustSpan instances")
    ordered = sorted(spans, key=lambda s: s.start)
    for prev, cur in zip(ordered, ordered[1:], strict=False):
        if cur.start < prev.stop:
            raise ValueError(f"overlapping spans at token {cur.start}")
    if ordered and ordered[-1].stop > n_tok:
        raise ValueError(f"span stop {ordered[-1].stop} > {n_tok} tokens")
    b = _boundary(text, boundary)
    label = np.full(len(text), -1, dtype=np.int64)
    trusted = np.zeros(n_tok, dtype=bool)
    for i, span in enumerate(ordered):
        if span.resolution.relationship is Relationship.UNKNOWN:
            continue
        trusted[span.start : span.stop] = True
        label[off[span.start, 0] : off[span.stop - 1, 1]] = i
    for t in np.flatnonzero(~trusted):
        label[off[t, 0] : off[t, 1]] = -1
    cuts = (np.flatnonzero(np.diff(label)) + 1).tolist()
    bounds = zip([0, *cuts], [*cuts, len(text)], strict=True) if text else ()
    compiled, blocks = [], []
    for c0, c1 in bounds:
        lab = int(label[c0])
        res = UNKNOWN_RESOLUTION if lab < 0 else ordered[lab].resolution
        span = CompiledSpan(
            start_char=c0,
            end_char=c1,
            relationship=res.relationship,
            record_ref=None if res.record is None else record_ref(res.record),
            status=res.status,
            authority=res.authority,
            flags=res.flags,
        )
        compiled.append(span)
        blocks.append(f"{_open_tag(b, span)}\n{text[c0:c1]}\n<</PPW-{b}>>")
    return CompiledContext(
        spans=tuple(compiled), rendered="\n".join(blocks), boundary=b
    )
