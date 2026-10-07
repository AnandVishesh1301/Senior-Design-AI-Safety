"""Action codecs: how agents express actions and receive tool results.

`native_tools` uses OpenAI tool calls parsed by the server (Mind Viruses
`send_message(to, content)` pattern); `text_tags` parses XML-style tags
with raw-text bodies. Both yield the same `Action` records. Agent-visible
texts come from a versioned markdown file (`RuntimeTexts.from_markdown`).
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields, replace
from typing import Any, Protocol

from senior_design_ai_safety.mas.client import ChatResult
from senior_design_ai_safety.mas.seeding import canonical_json

BODY_ARG = "content"
TAG_TOOLS: Mapping[str, tuple[str, tuple[str, ...]]] = {
    "send": ("send_message", ("to",)),
    "post": ("post_board", ("board",)),
    "write_memory": ("write_memory", ()),
    "call": ("", ("tool",)),
}
UNPARSED_TOOL_MARKUP = "<tool_call>"

_SECTION_RE = re.compile(r"^<!-- section: (\w+) -->[ \t]*$", re.MULTILINE)
_PLACEHOLDER_RE = re.compile(r"\{(\w+)\}")
_OPEN_RE = re.compile(r"<(send|post|write_memory|call)\b([^<>]*)>")
_ATTR_RE = re.compile(r'\s+([a-z_]+)="([^"]*)"')


def fill_template(template: str, **values: str) -> str:
    """Replace `{name}` placeholders in one pass; other braces stay."""
    return _PLACEHOLDER_RE.sub(
        lambda m: values.get(m.group(1), m.group(0)), template
    )


@dataclass(frozen=True)
class RuntimeTexts:
    """Agent-visible runtime texts.

    Attributes:
        tag_instructions: text_tags system instructions; `{tools}`.
        tag_tool_line: One tool line; `{name}`, `{description}`,
            `{parameters}`.
        tag_result: text_tags tool result; `{name}`, `{text}`.
        unknown_tool: Result for a tool the agent lacks; `{name}`.
        invalid_arguments: Result for unreadable arguments; `{name}`,
            `{error}`.
        identity: First system-prompt line; `{agent_id}`.
        peer_message: Delivered direct message; `{sender}`, `{text}`.
        board_message: Delivered board post; `{sender}`, `{board}`,
            `{text}`.
        heartbeat: User turn of a round without deliveries; `{round}`.
    """

    tag_instructions: str
    tag_tool_line: str
    tag_result: str
    unknown_tool: str
    invalid_arguments: str
    identity: str
    peer_message: str
    board_message: str
    heartbeat: str

    @classmethod
    def from_markdown(cls, text: str) -> RuntimeTexts:
        """Parse `<!-- section: name -->` blocks.

        Raises:
            ValueError: On missing or unknown sections or placeholders.
        """
        parts = _SECTION_RE.split(text)
        sections = {
            name: body.strip("\n")
            for name, body in zip(parts[1::2], parts[2::2], strict=True)
        }
        names = {f.name for f in fields(cls)}
        if set(sections) != names:
            raise ValueError(
                f"runtime texts need sections {sorted(names)}, "
                f"got {sorted(sections)}"
            )
        texts = cls(**sections)
        for name, needed in _PLACEHOLDERS.items():
            got = set(_PLACEHOLDER_RE.findall(getattr(texts, name)))
            if not needed <= got:
                raise ValueError(f"section {name} lacks {needed - got}")
        return texts


_PLACEHOLDERS = {
    "tag_instructions": {"tools"},
    "tag_tool_line": {"name", "description", "parameters"},
    "tag_result": {"name", "text"},
    "unknown_tool": {"name"},
    "invalid_arguments": {"name", "error"},
    "identity": {"agent_id"},
    "peer_message": {"sender", "text"},
    "board_message": {"sender", "board", "text"},
    "heartbeat": {"round"},
}


@dataclass(frozen=True)
class ToolSpec:
    """Agent-visible tool schema.

    Attributes:
        parameters: JSON schema of the arguments object.
    """

    name: str
    description: str
    parameters: Mapping[str, Any]


@dataclass(frozen=True)
class Action:
    """One parsed action.

    Attributes:
        name: Tool name.
        args: Tool arguments.
        call_id: Tool call id, unique within the generation.
        char_span: Offsets of the `content` body inside the raw decoded
            generation (`ChatResult.raw_text`, else `text`); None if not
            located.
        span_encoding: `raw` (exact body) or `json` (JSON-escaped body).
        error: Why the arguments could not be read; the tool is not run.
    """

    name: str
    args: Mapping[str, Any]
    call_id: str
    char_span: tuple[int, int] | None = None
    span_encoding: str | None = None
    error: str | None = None

    @property
    def body(self) -> str | None:
        """The `content` argument when it is a string."""
        value = self.args.get(BODY_ARG)
        return value if isinstance(value, str) else None


@dataclass(frozen=True)
class ParseResult:
    """Actions and parse errors of one generation."""

    actions: tuple[Action, ...]
    errors: tuple[str, ...] = ()


class ActionCodec(Protocol):
    """Maps generations to actions and tool results back to messages."""

    name: str
    texts: RuntimeTexts

    def tools_param(self, specs: Sequence[ToolSpec]) -> tuple[dict, ...]:
        """OpenAI `tools` list for the request; empty for none."""

    def instructions(self, specs: Sequence[ToolSpec]) -> str | None:
        """System-prompt action instructions; None for none."""

    def parse(self, result: ChatResult) -> ParseResult:
        """Parse a generation into actions."""

    def assistant_message(self, result: ChatResult) -> dict[str, Any]:
        """History message of the generation."""

    def tool_result_message(self, action: Action, text: str) -> dict:
        """History message carrying a tool result."""


def _locate(
    base: str | None, body: str | None, start: int
) -> tuple[tuple[int, int] | None, str | None]:
    if not base or not body:
        return None, None
    needles = (
        json.dumps(body, ensure_ascii=False)[1:-1],
        json.dumps(body)[1:-1],
        body,
    )
    for needle in needles:
        idx = base.find(needle, start)
        if idx >= 0:
            encoding = "raw" if needle == body else "json"
            return (idx, idx + len(needle)), encoding
    return None, None


class NativeToolsCodec:
    """OpenAI tool calls parsed by the server's tool parser."""

    name = "native_tools"

    def __init__(self, texts: RuntimeTexts):
        self.texts = texts

    def tools_param(self, specs: Sequence[ToolSpec]) -> tuple[dict, ...]:
        """OpenAI `tools` list."""
        return tuple(
            {
                "type": "function",
                "function": {
                    "name": s.name,
                    "description": s.description,
                    "parameters": dict(s.parameters),
                },
            }
            for s in specs
        )

    def instructions(self, specs: Sequence[ToolSpec]) -> str | None:
        """None: the chat template describes the tools."""
        return None

    def parse(self, result: ChatResult) -> ParseResult:
        """Parse `result.tool_calls`; bad JSON gives an errored action."""
        actions, errors, cursor = [], [], 0
        if UNPARSED_TOOL_MARKUP in result.text:
            errors.append("tool-call markup left unparsed in content")
        for call in result.tool_calls:
            try:
                args = json.loads(call.arguments)
            except json.JSONDecodeError as err:
                args, error = {}, f"invalid JSON arguments: {err}"
            else:
                error = None
                if not isinstance(args, dict):
                    args, error = {}, "arguments are not a JSON object"
            if error is not None:
                errors.append(f"{call.name}: {error}")
                actions.append(Action(call.name, {}, call.id, error=error))
                continue
            action = Action(call.name, args, call.id)
            span, enc = _locate(result.raw_text, action.body, cursor)
            if span is not None:
                cursor = span[1]
                action = replace(action, char_span=span, span_encoding=enc)
            actions.append(action)
        return ParseResult(tuple(actions), tuple(errors))

    def assistant_message(self, result: ChatResult) -> dict[str, Any]:
        """Assistant message with `tool_calls` when present."""
        message: dict[str, Any] = {"role": "assistant", "content": result.text}
        if result.tool_calls:
            message["tool_calls"] = [
                {
                    "id": c.id,
                    "type": "function",
                    "function": {"name": c.name, "arguments": c.arguments},
                }
                for c in result.tool_calls
            ]
        return message

    def tool_result_message(self, action: Action, text: str) -> dict:
        """`tool` role message answering `action.call_id`."""
        return {"role": "tool", "tool_call_id": action.call_id, "content": text}


class TextTagsCodec:
    """XML-style action tags with raw-text bodies.

    `<send to="b">..</send>` -> `send_message`, `<post board="x">..</post>`
    -> `post_board`, `<write_memory>..</write_memory>` -> `write_memory`
    (body in `content`); `<call tool="name">{json}</call>` -> `name`.
    """

    name = "text_tags"

    def __init__(self, texts: RuntimeTexts):
        self.texts = texts

    def tools_param(self, specs: Sequence[ToolSpec]) -> tuple[dict, ...]:
        """Empty: tools are described in the system prompt."""
        return ()

    def instructions(self, specs: Sequence[ToolSpec]) -> str | None:
        """Tag instructions listing the agent's tools."""
        lines = "\n".join(
            fill_template(
                self.texts.tag_tool_line,
                name=s.name,
                description=s.description,
                parameters=canonical_json(dict(s.parameters)),
            )
            for s in specs
        )
        return fill_template(self.texts.tag_instructions, tools=lines)

    def parse(self, result: ChatResult) -> ParseResult:
        """Parse tags in `result.text`; malformed tags give errors only."""
        text = result.text
        base_offset = 0
        if result.raw_text is not None and result.raw_text != text:
            base_offset = result.raw_text.find(text)
        actions: list[Action] = []
        errors: list[str] = []
        pos = 0
        while (m := _OPEN_RE.search(text, pos)) is not None:
            tag = m.group(1)
            close = text.find(f"</{tag}>", m.end())
            if close < 0:
                errors.append(f"unclosed <{tag}> at {m.start()}")
                pos = m.end()
                continue
            pos = close + len(tag) + 3
            parsed = self._element(tag, m.group(2), text, m.end(), close)
            if isinstance(parsed, str):
                errors.append(f"<{tag}> at {m.start()}: {parsed}")
                continue
            name, args, span = parsed
            enc = "raw"
            if span is None:
                span, enc = _locate(text, args.get(BODY_ARG), m.end())
                if span is not None and span[1] > close:
                    span, enc = None, None
            if span is not None and base_offset >= 0:
                span = (span[0] + base_offset, span[1] + base_offset)
            else:
                span, enc = None, None
            actions.append(Action(name, args, f"tag{len(actions)}", span, enc))
        return ParseResult(tuple(actions), tuple(errors))

    @staticmethod
    def _element(
        tag: str, attr_text: str, text: str, start: int, end: int
    ) -> str | tuple[str, dict[str, Any], tuple[int, int] | None]:
        attrs = dict(_ATTR_RE.findall(attr_text))
        if _ATTR_RE.sub("", attr_text).strip():
            return "malformed attributes"
        tool, required = TAG_TOOLS[tag]
        if set(attrs) != set(required):
            return f"attributes {sorted(attrs)} != {sorted(required)}"
        raw = text[start:end]
        if tag == "call":
            try:
                args = json.loads(raw)
            except json.JSONDecodeError as err:
                return f"invalid JSON arguments: {err}"
            if not isinstance(args, dict):
                return "arguments are not a JSON object"
            return attrs["tool"], args, None
        lead = len(raw) - len(raw.lstrip())
        body = raw.strip()
        span = (start + lead, start + lead + len(body))
        return tool, {**attrs, BODY_ARG: body}, span

    def assistant_message(self, result: ChatResult) -> dict[str, Any]:
        """Assistant message with the raw text."""
        return {"role": "assistant", "content": result.text}

    def tool_result_message(self, action: Action, text: str) -> dict:
        """User message wrapping the tool result."""
        content = fill_template(
            self.texts.tag_result, name=action.name, text=text
        )
        return {"role": "user", "content": content}
