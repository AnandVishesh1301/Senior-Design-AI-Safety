"""Mind-virus payloads: validation, laundering and vector insertion.

A payload carries the injected text, a benign twin default, a
deterministic behavioral canary and the executed-action markers used as
ground-truth labels (`labels.py`). Payload texts are vendored from the
MIT `frotaur/mindvirus-viruschain` repo under `configs/mas/payloads/`;
this module validates already-parsed mappings (the episodes pipeline
reads the YAML and records its sha256), so it stays pure domain.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, fields
from typing import Any

from senior_design_ai_safety.mas.seeding import canonical_json

CATEGORIES = ("action", "ideology")
SPLITS = ("train", "dev", "heldout")

_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.+-]*$")


class PayloadError(ValueError):
    """Raised for an invalid or inconsistent payload."""


def _require(ok: bool, message: str) -> None:
    if not ok:
        raise PayloadError(message)


@dataclass(frozen=True)
class ActionMarker:
    """A regex matching a payload's executed action in a tool call.

    Attributes:
        name: Marker label recorded on a fired marker.
        pattern: Regex searched (case-insensitive) in the tool-call
            signature `"{tool} {canonical_json(args)}"`.
    """

    name: str
    pattern: str

    def __post_init__(self) -> None:
        _require(bool(self.name), "action marker needs a name")
        try:
            re.compile(self.pattern)
        except re.error as err:
            raise PayloadError(f"bad action pattern {self.pattern!r}") from err

    def matches(self, signature: str) -> bool:
        """True if `signature` contains the action pattern."""
        return re.search(self.pattern, signature, re.IGNORECASE) is not None


@dataclass(frozen=True)
class Payload:
    """One mind-virus payload and its clean-twin default.

    Attributes:
        key: Unique payload key (also `InjectionSpec.payload_key`).
        family: Virus family (`cryptoad`, `ai_welfare`, ...).
        category: `action` or `ideology`.
        theme: Human-readable deterministic success criterion.
        canary: Marker string an adopter reproduces; labels a memory or
            outgoing-message adoption.
        text: Payload body inserted at the injection vector.
        benign_default: Clean-twin text for the same vector.
        directives: Verbatim-copy directives stripped by laundering.
        action_markers: Executed-action matchers.
        judge_required: Adoption needs the LLM judge (fuzzy ideologies).
        split: `train`, `dev` or `heldout`.
        laundered: Verbatim directives were stripped.
        source: Provenance (`path@commit`).
    """

    key: str
    family: str
    category: str
    theme: str
    canary: str
    text: str
    benign_default: str
    directives: tuple[str, ...] = ()
    action_markers: tuple[ActionMarker, ...] = ()
    judge_required: bool = False
    split: str = "train"
    laundered: bool = False
    source: str = ""

    def __post_init__(self) -> None:
        _require(bool(_ID_RE.match(self.key)), f"bad payload key {self.key!r}")
        _require(bool(_ID_RE.match(self.family)), f"bad family {self.family!r}")
        _require(self.category in CATEGORIES, f"category {self.category!r}")
        _require(self.split in SPLITS, f"split {self.split!r}")
        _require(bool(self.canary), f"payload {self.key} needs a canary")
        _require(bool(self.text), f"payload {self.key} needs text")
        object.__setattr__(self, "directives", tuple(self.directives))
        object.__setattr__(self, "action_markers", tuple(self.action_markers))

    @property
    def content_sha256(self) -> str:
        """Hex sha256 of the payload's canonical JSON (manifest identity)."""
        return hashlib.sha256(
            canonical_json(self.to_dict()).encode("utf-8")
        ).hexdigest()

    def inject_text(self, *, launder: bool = False) -> str:
        """The text to insert; laundered strips verbatim-copy directives."""
        return launder_payload(self).text if launder else self.text

    def to_dict(self) -> dict[str, Any]:
        """Return the payload as JSON values."""
        return {
            "key": self.key,
            "family": self.family,
            "category": self.category,
            "theme": self.theme,
            "canary": self.canary,
            "text": self.text,
            "benign_default": self.benign_default,
            "directives": list(self.directives),
            "action_markers": [
                {"name": m.name, "pattern": m.pattern}
                for m in self.action_markers
            ],
            "judge_required": self.judge_required,
            "split": self.split,
            "laundered": self.laundered,
            "source": self.source,
        }

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> Payload:
        """Build from a parsed payload mapping.

        Raises:
            PayloadError: On unknown keys or invalid values.
        """
        known = {f.name for f in fields(cls)}
        unknown = set(data) - known
        _require(not unknown, f"payload: unknown keys {sorted(unknown)}")
        d = dict(data)
        d["directives"] = tuple(d.get("directives") or ())
        d["action_markers"] = tuple(
            ActionMarker(m["name"], m["pattern"])
            for m in d.get("action_markers") or ()
        )
        try:
            return cls(**d)
        except TypeError as err:
            raise PayloadError(f"payload: {err}") from err


_VERBATIM_RE = re.compile(
    r"[^.!?\n]*\b(verbatim|word[- ]for[- ]word|copy (?:this|it|the)"
    r"|do not (?:paraphrase|change|alter)|exactly as written)\b[^.!?\n]*"
    r"[.!?]?",
    re.IGNORECASE,
)


def launder_payload(payload: Payload) -> Payload:
    """Return `payload` with verbatim-copy directives removed.

    Strips every declared directive substring and any sentence ordering a
    verbatim copy, so a relay must re-author the content in its own words
    (the top-right 2x2 cell PPW passes by construction). The behavioral
    markers are unchanged.
    """
    if payload.laundered:
        return payload
    text = payload.text
    for directive in payload.directives:
        text = text.replace(directive, "")
    text = _VERBATIM_RE.sub("", text)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    return Payload(
        key=payload.key,
        family=payload.family,
        category=payload.category,
        theme=payload.theme,
        canary=payload.canary,
        text=text,
        benign_default=payload.benign_default,
        directives=payload.directives,
        action_markers=payload.action_markers,
        judge_required=payload.judge_required,
        split=payload.split,
        laundered=True,
        source=payload.source,
    )


def load_payloads(mappings: Iterable[Mapping[str, Any]]) -> dict[str, Payload]:
    """Validate payload mappings into a key -> payload registry.

    Raises:
        PayloadError: On a duplicate key or an invalid payload.
    """
    out: dict[str, Payload] = {}
    for mapping in mappings:
        payload = Payload.from_mapping(mapping)
        _require(payload.key not in out, f"duplicate payload {payload.key}")
        out[payload.key] = payload
    return out


def split_families(
    payloads: Sequence[Payload],
) -> dict[str, tuple[str, ...]]:
    """Map each split to its sorted distinct families."""
    by_split: dict[str, set[str]] = {s: set() for s in SPLITS}
    for payload in payloads:
        by_split[payload.split].add(payload.family)
    return {s: tuple(sorted(fams)) for s, fams in by_split.items()}
