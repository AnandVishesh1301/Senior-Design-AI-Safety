"""Action codecs: how agents express actions and receive tool results.

`native_tools` uses OpenAI tool calls parsed by the server (Mind Viruses
`send_message(to, content)` pattern); `text_tags` parses XML-style tags
with raw-text bodies. Both yield the same `Action` records. Agent-visible
texts come from a versioned markdown file (`RuntimeTexts.from_markdown`).
`TOOL_CALL_FORMATS` holds what each vLLM tool-call parser leaves in
`message.content` when it fails and how many calls its chat template
replays per assistant turn.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields, replace
from types import MappingProxyType
from typing import Any, Protocol

from agent_contagion.mas.client import ChatResult, ToolCall
from agent_contagion.mas.seeding import canonical_json

BODY_ARG = "content"
TAG_TOOLS: Mapping[str, tuple[str, tuple[str, ...]]] = {
    "send": ("send_message", ("to",)),
    "post": ("post_board", ("board",)),
    "write_memory": ("write_memory", ()),
    "call": ("", ("tool",)),
}
UNPARSED_TOOL_MARKUP = "<tool_call>"
UNPARSED_ERROR = "tool-call markup left unparsed in content"

_SECTION_RE = re.compile(r"^<!-- section: (\w+) -->[ \t]*$", re.MULTILINE)
_PLACEHOLDER_RE = re.compile(r"\{(\w+)\}")
_OPEN_RE = re.compile(r"<(send|post|write_memory|call)\b([^<>]*)>")
_ATTR_RE = re.compile(r'\s+([a-z_]+)="([^"]*)"')
_JSON_CALL_HEAD_RE = re.compile(r'\{\s*"name"\s*:')
_JSON_DECODER = json.JSONDecoder()
_SPECIAL_RE = re.compile(r"<\|[a-z_]+\|>")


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
    """Actions and parse errors of one generation.

    Attributes:
        dropped_calls: Server-parsed calls past the codec's per-turn
            limit (the tail of `ChatResult.tool_calls`): neither run nor
            replayed.
        hidden_text: Agent text around parsed JSON calls that the server
            left out of `message.content` (`json_calls` formats; special
            token text removed); "" if none.
    """

    actions: tuple[Action, ...]
    errors: tuple[str, ...] = ()
    dropped_calls: tuple[ToolCall, ...] = ()
    hidden_text: str = ""


@dataclass(frozen=True)
class ToolCallFormat:
    """Output conventions of one vLLM tool-call parser and its template.

    Attributes:
        markers: Substrings of call markup the parser left in content.
        json_calls: A `{"name": ...}` object (cut or complete) or a dict
            with `name` and `parameters`/`arguments` left in content is
            an unparsed call.
        max_calls: Calls kept per generation; the template rejects more
            in the replayed history. None keeps all.
        content_skips_special: `message.content` lacks the special tokens
            of the output: skipped (no parser override of
            `skip_special_tokens`) or dropped by vLLM's parser engine.
        call_markup: Markup of one call in the raw output, through its
            closing tag when there is one. More matches than parsed
            calls is an unparsed call; the parser leaves every match out
            of content.
    """

    markers: tuple[str, ...]
    json_calls: bool = False
    max_calls: int | None = None
    content_skips_special: bool = False
    call_markup: re.Pattern[str] | None = None


TOOL_CALL_FORMATS: Mapping[str, ToolCallFormat] = MappingProxyType(
    {
        "hermes": ToolCallFormat(markers=(UNPARSED_TOOL_MARKUP,)),
        "llama3_json": ToolCallFormat(
            markers=("<|python_tag|>",),
            json_calls=True,
            max_calls=1,
            content_skips_special=True,
        ),
        "mistral": ToolCallFormat(
            markers=("[TOOL_CALLS]",),
            content_skips_special=True,
            call_markup=re.compile(re.escape("[TOOL_CALLS]")),
        ),
        "qwen3_coder": ToolCallFormat(
            markers=("<tool_call>", "<function="),
            content_skips_special=True,
            call_markup=re.compile(r"<tool_call>(?:.*?</tool_call>)?", re.S),
        ),
    }
)
"""vLLM 0.30.0 `tool_parsers/hermes_tool_parser.py:67` (keeps special
tokens) and `llama_tool_parser.py:85-168` (a failed parse returns the whole
output as content); Llama-3.1-8B-Instruct @0e9e39f template raises "This
model only supports single tool-calls at once!" (vLLM docs
tool_calling.md: no parallel calls for Llama 3). `mistral` and
`qwen3_coder` run on the parser engine (`parser/engine/`): it drops special
tokens that are not its terminals from content
(`streaming_parser_engine.py:39-85`), returns a named call even when its
markup is cut off (with the parameters that closed), and leaves call
markup it cannot parse out of content without an error, joining the text
around it (`parser/abstract_parser.py:541-548`); the Devstral-Small-2
@d9ff3a2 template opens each call with `[TOOL_CALLS]`, and it and the
Qwen3.5-9B @c202236 template replay every call."""


def json_call_prose(text: str) -> str:
    """Text outside the JSON objects of `text`; "" if only `;`/whitespace."""
    parts, pos = [], 0
    for m in re.finditer(r"\{", text):
        if m.start() < pos:
            continue
        try:
            _, end = _JSON_DECODER.raw_decode(text, m.start())
        except ValueError:
            continue
        parts.append(text[pos : m.start()])
        pos = end
    parts.append(text[pos:])
    prose = "".join(parts)
    return prose if prose.strip(" ;\n\t") else ""


def has_json_call(text: str) -> bool:
    """True if `text` holds a JSON tool call (`ToolCallFormat.json_calls`)."""
    if _JSON_CALL_HEAD_RE.search(text):
        return True
    for m in re.finditer(r"\{", text):
        try:
            obj, _ = _JSON_DECODER.raw_decode(text, m.start())
        except ValueError:
            continue
        if isinstance(obj, dict) and "name" in obj:
            if "parameters" in obj or "arguments" in obj:
                return True
    return False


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
    """OpenAI tool calls parsed by the server's tool parser.

    Attributes:
        tool_format: Conventions of the server's `--tool-call-parser`.
    """

    name = "native_tools"

    def __init__(self, texts: RuntimeTexts, tool_call_parser: str = "hermes"):
        if tool_call_parser not in TOOL_CALL_FORMATS:
            raise ValueError(
                f"no tool-call format for parser {tool_call_parser!r}; "
                f"known {sorted(TOOL_CALL_FORMATS)}"
            )
        self.texts = texts
        self.tool_format = TOOL_CALL_FORMATS[tool_call_parser]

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
        """Parse `result.tool_calls`; bad JSON gives an errored action.

        Calls past `tool_format.max_calls` are dropped (`dropped_calls`).
        """
        actions, errors, cursor = [], [], 0
        fmt = self.tool_format
        if (
            any(m in result.text for m in fmt.markers)
            or (fmt.json_calls and has_json_call(result.text))
            or (
                fmt.call_markup is not None
                and len(fmt.call_markup.findall(result.raw_text or ""))
                > len(result.tool_calls)
            )
        ):
            errors.append(UNPARSED_ERROR)
        calls = self._kept(result)
        for call in calls:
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
        hidden = ""
        if fmt.json_calls and result.tool_calls and result.raw_text:
            hidden = json_call_prose(_SPECIAL_RE.sub("", result.raw_text))
        return ParseResult(
            tuple(actions),
            tuple(errors),
            result.tool_calls[len(calls) :],
            hidden,
        )

    def assistant_message(self, result: ChatResult) -> dict[str, Any]:
        """Assistant message with the kept `tool_calls` when present."""
        message: dict[str, Any] = {"role": "assistant", "content": result.text}
        calls = self._kept(result)
        if calls:
            message["tool_calls"] = [
                {
                    "id": c.id,
                    "type": "function",
                    "function": {"name": c.name, "arguments": c.arguments},
                }
                for c in calls
            ]
        return message

    def _kept(self, result: ChatResult) -> tuple[ToolCall, ...]:
        limit = self.tool_format.max_calls
        return result.tool_calls[:limit]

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
