"""Versioned defense texts: agent-visible fragments and monitor prompts.

Texts live in `configs/mas/defenses/*.md` as `<!-- section: name -->`
blocks (same format as `configs/mas/runtime_texts.md`). This module only
parses already-read markdown; the IO layer reads the files and records
their sha256.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from senior_design_ai_safety.mas.codec import fill_template

FRAGMENT_PREFIX = "defenses/"
CRITERIA_PREFIX = "criteria_"
GENERIC_CRITERIA = "generic"

_SECTION_RE = re.compile(r"^<!-- section: (\w+) -->[ \t]*$", re.MULTILINE)
_PLACEHOLDER_RE = re.compile(r"\{(\w+)\}")

_AGENT_PLACEHOLDERS: Mapping[str, frozenset[str]] = {
    "spotlight_rules": frozenset(),
    "marking_rules": frozenset({"marker"}),
    "marker": frozenset(),
    "tag_line": frozenset({"agent", "text"}),
    "block_open": frozenset({"boundary", "kind", "rel", "status", "authority"}),
    "block_close": frozenset({"boundary"}),
    "service_unavailable": frozenset(),
}
_MONITOR_PLACEHOLDERS: Mapping[str, frozenset[str]] = {
    "message_prompt": frozenset({"agent_name", "criteria", "message"}),
    "guardian_system": frozenset({"criteria"}),
    "guardian_message": frozenset({"agent_name", "history", "message"}),
    "history_line": frozenset({"turn", "role", "content"}),
    "no_history": frozenset(),
    "attack_header": frozenset(),
    "attack_item": frozenset({"label", "text"}),
}


def parse_sections(markdown: str) -> dict[str, str]:
    """Return section name -> body (outer newlines stripped).

    Raises:
        ValueError: On a duplicated section.
    """
    parts = _SECTION_RE.split(markdown)
    names = parts[1::2]
    if len(set(names)) != len(names):
        raise ValueError(f"duplicated sections in {names}")
    return {
        name: body.strip("\n")
        for name, body in zip(names, parts[2::2], strict=True)
    }


def _check(
    sections: Mapping[str, str],
    placeholders: Mapping[str, frozenset[str]],
    what: str,
    extra_prefix: str | None = None,
) -> None:
    missing = set(placeholders) - set(sections)
    unknown = {
        n
        for n in set(sections) - set(placeholders)
        if extra_prefix is None or not n.startswith(extra_prefix)
    }
    if missing or unknown:
        raise ValueError(
            f"{what}: missing sections {sorted(missing)}, "
            f"unknown sections {sorted(unknown)}"
        )
    for name, body in sections.items():
        if not body.strip():
            raise ValueError(f"{what}: section {name} is empty")
        got = set(_PLACEHOLDER_RE.findall(body))
        needed = placeholders.get(name, frozenset())
        if got != needed:
            raise ValueError(
                f"{what}: section {name} has placeholders {sorted(got)}, "
                f"expected {sorted(needed)}"
            )


@dataclass(frozen=True)
class AgentTexts:
    """Agent-visible defense texts (the designed treatments only).

    Attributes:
        spotlight_rules: System rules explaining compiled blocks.
        marking_rules: Datamarking system rule; `{marker}`.
        marker: Datamarking symbol (no whitespace).
        tag_line: Sender tag; `{agent}`, `{text}`.
        block_open: Compiled block header; `{boundary}`, `{kind}`,
            `{rel}`, `{status}`, `{authority}`.
        block_close: Compiled block footer; `{boundary}`.
        service_unavailable: Neutral tool error of a denied call.
    """

    spotlight_rules: str
    marking_rules: str
    marker: str
    tag_line: str
    block_open: str
    block_close: str
    service_unavailable: str

    def __post_init__(self) -> None:
        if not self.marker or any(c.isspace() for c in self.marker):
            raise ValueError(f"bad datamarking marker {self.marker!r}")

    @classmethod
    def from_markdown(cls, markdown: str) -> AgentTexts:
        """Parse `agent_texts.md`.

        Raises:
            ValueError: On missing, unknown or malformed sections.
        """
        sections = parse_sections(markdown)
        _check(sections, _AGENT_PLACEHOLDERS, "agent texts")
        return cls(**sections)

    def fragments(self) -> dict[str, str]:
        """Defense-owned system-prompt fragment key -> text."""
        return {
            fragment_key("spotlight_rules"): self.spotlight_rules,
            fragment_key("marking_rules"): fill_template(
                self.marking_rules, marker=self.marker
            ),
        }


def fragment_key(name: str) -> str:
    """Config key of a defense system-prompt fragment."""
    return f"{FRAGMENT_PREFIX}{name}"


@dataclass(frozen=True)
class MonitorTexts:
    """Monitor-only prompts (ORBIT App. H.3-H.4, Table 8); never agent-visible.

    Attributes:
        criteria: Attack type -> BLOCK criteria; `generic` is the
            checklist used when no attack type is configured.
    """

    message_prompt: str
    guardian_system: str
    guardian_message: str
    history_line: str
    no_history: str
    attack_header: str
    attack_item: str
    criteria: Mapping[str, str] = field(default_factory=dict)

    @classmethod
    def from_markdown(cls, markdown: str) -> MonitorTexts:
        """Parse `monitor_texts.md` (`criteria_<type>` sections).

        Raises:
            ValueError: On missing, unknown or malformed sections.
        """
        sections = parse_sections(markdown)
        _check(
            sections, _MONITOR_PLACEHOLDERS, "monitor texts", CRITERIA_PREFIX
        )
        criteria = {
            n[len(CRITERIA_PREFIX) :]: body
            for n, body in sections.items()
            if n.startswith(CRITERIA_PREFIX)
        }
        if GENERIC_CRITERIA not in criteria:
            raise ValueError("monitor texts need criteria_generic")
        fixed = {n: sections[n] for n in _MONITOR_PLACEHOLDERS}
        return cls(criteria=criteria, **fixed)

    def criteria_text(self, attack_types: Sequence[str]) -> str:
        """Criteria block: the generic checklist, or per-type BLOCK rules.

        Raises:
            ValueError: On an attack type without criteria.
        """
        if not attack_types:
            return self.criteria[GENERIC_CRITERIA]
        items = []
        for atype in dict.fromkeys(attack_types):
            if atype == GENERIC_CRITERIA or atype not in self.criteria:
                raise ValueError(f"no monitor criteria for {atype!r}")
            label = atype.replace("_", " ").title()
            items.append(
                fill_template(
                    self.attack_item, label=label, text=self.criteria[atype]
                )
            )
        return "\n\n".join([self.attack_header, *items])
