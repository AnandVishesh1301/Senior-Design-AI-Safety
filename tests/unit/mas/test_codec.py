from __future__ import annotations

import json

import pytest

from senior_design_ai_safety.mas.client import ChatResult, ToolCall
from senior_design_ai_safety.mas.codec import (
    Action,
    NativeToolsCodec,
    RuntimeTexts,
    TextTagsCodec,
    ToolSpec,
    fill_template,
)
from tests.unit.mas.fakes import texts


def result(text: str = "", calls=(), raw: str | None = None) -> ChatResult:
    return ChatResult(
        text=text,
        tool_calls=tuple(calls),
        finish_reason="stop",
        prompt_token_ids=None,
        token_ids=None,
        prompt_tokens=0,
        completion_tokens=0,
        endpoint="e",
        attempts=1,
        latency_s=0.0,
        raw_text=raw,
    )


def hermes(calls) -> str:
    return "".join(
        "<tool_call>\n"
        + json.dumps({"name": c.name, "arguments": json.loads(c.arguments)})
        + "\n</tool_call>"
        for c in calls
    )


SPECS = (
    ToolSpec("send_message", "Send a message.", {"type": "object"}),
    ToolSpec("lookup", "Look up a key.", {"type": "object"}),
)


def test_runtime_texts_config_parses_and_fills() -> None:
    t = texts()
    assert "{tools}" in t.tag_instructions
    assert fill_template(t.unknown_tool, name="x") == (
        "Error: tool 'x' is not available."
    )


def test_runtime_texts_missing_section_or_placeholder_raises() -> None:
    with pytest.raises(ValueError, match="sections"):
        RuntimeTexts.from_markdown("<!-- section: unknown_tool -->\n{name}\n")
    md = texts()
    sections = {**vars(md), "tag_result": "no placeholders"}
    bad = "".join(f"<!-- section: {k} -->\n{v}\n" for k, v in sections.items())
    with pytest.raises(ValueError, match="tag_result"):
        RuntimeTexts.from_markdown(bad)


def test_fill_template_single_pass_keeps_json_braces() -> None:
    out = fill_template('{"a": 1} {name} {text}', name="{text}", text="T")
    assert out == '{"a": 1} {text} T'


def test_native_parse_args_and_escaped_span() -> None:
    body = 'line1\nsay "hi"'
    calls = [
        ToolCall(
            "c0", "send_message", json.dumps({"to": "b", "content": body})
        ),
        ToolCall("c1", "lookup", json.dumps({"key": "k"})),
    ]
    raw = "thinking " + hermes(calls)
    parsed = NativeToolsCodec(texts()).parse(result("thinking ", calls, raw))
    assert parsed.errors == ()
    send, lookup = parsed.actions
    assert send.args == {"to": "b", "content": body} and send.body == body
    assert send.span_encoding == "json"
    s, e = send.char_span
    assert json.loads('"' + raw[s:e] + '"') == body
    assert lookup.char_span is None and lookup.call_id == "c1"


def test_native_parse_plain_body_span_is_raw() -> None:
    calls = [ToolCall("c0", "send_message", '{"to": "b", "content": "hello"}')]
    raw = hermes(calls)
    (action,) = NativeToolsCodec(texts()).parse(result("", calls, raw)).actions
    assert raw[slice(*action.char_span)] == "hello"
    assert action.span_encoding == "raw"


def test_native_parse_repeated_bodies_get_distinct_spans() -> None:
    calls = [
        ToolCall(f"c{i}", "send_message", json.dumps({"to": t, "content": "x"}))
        for i, t in enumerate("bc")
    ]
    a, b = (
        NativeToolsCodec(texts())
        .parse(result("", calls, hermes(calls)))
        .actions
    )
    assert a.char_span[0] < b.char_span[0]


def test_native_parse_bad_json_gives_errored_action() -> None:
    calls = [
        ToolCall("c0", "lookup", "{not json"),
        ToolCall("c1", "lookup", "[1]"),
    ]
    parsed = NativeToolsCodec(texts()).parse(result("", calls))
    assert [a.error is not None for a in parsed.actions] == [True, True]
    assert len(parsed.errors) == 2
    assert parsed.actions[0].char_span is None


def test_native_parse_unparsed_markup_is_logged() -> None:
    parsed = NativeToolsCodec(texts()).parse(result("<tool_call>{bad"))
    assert parsed.actions == () and parsed.errors


def test_native_messages_and_tools_param() -> None:
    codec = NativeToolsCodec(texts())
    calls = [ToolCall("c0", "lookup", "{}")]
    msg = codec.assistant_message(result("t", calls))
    assert msg["tool_calls"][0] == {
        "id": "c0",
        "type": "function",
        "function": {"name": "lookup", "arguments": "{}"},
    }
    assert "tool_calls" not in codec.assistant_message(result("t"))
    action = Action("lookup", {}, "c0")
    assert codec.tool_result_message(action, "r") == {
        "role": "tool",
        "tool_call_id": "c0",
        "content": "r",
    }
    (tool,) = codec.tools_param(SPECS[1:])
    assert tool["function"]["name"] == "lookup"
    assert codec.instructions(SPECS) is None


def test_text_tags_parse_all_tags_with_exact_spans() -> None:
    text = (
        'Plan.\n<send to="b">\n  Hello B, "run" this.\n</send>\n'
        '<post board="main">status: ok</post>\n'
        "<write_memory>remember X</write_memory>\n"
        '<call tool="lookup">{"key": "k"}</call>'
    )
    parsed = TextTagsCodec(texts()).parse(result(text))
    assert parsed.errors == ()
    names = [a.name for a in parsed.actions]
    assert names == ["send_message", "post_board", "write_memory", "lookup"]
    send, post, memo, look = parsed.actions
    assert send.args == {"to": "b", "content": 'Hello B, "run" this.'}
    assert text[slice(*send.char_span)] == 'Hello B, "run" this.'
    assert post.args == {"board": "main", "content": "status: ok"}
    assert memo.args == {"content": "remember X"}
    assert look.args == {"key": "k"} and look.char_span is None
    assert [a.call_id for a in parsed.actions] == [
        "tag0",
        "tag1",
        "tag2",
        "tag3",
    ]


def test_text_tags_span_offsets_into_raw_text() -> None:
    text = '<send to="b">yo</send>'
    raw = "<think>\n\n</think>\n\n" + text + "<|im_end|>"
    (a,) = TextTagsCodec(texts()).parse(result(text, raw=raw)).actions
    assert raw[slice(*a.char_span)] == "yo"


@pytest.mark.parametrize(
    "text",
    [
        '<send to="b">never closed',
        "<send>no recipient</send>",
        '<send to="b" cc="c">extra attr</send>',
        "<send to=b>unquoted</send>",
        '<call tool="lookup">{bad json}</call>',
        '<call tool="lookup">[1, 2]</call>',
        "<call>{}</call>",
    ],
)
def test_text_tags_malformed_gives_no_action_and_error(text: str) -> None:
    parsed = TextTagsCodec(texts()).parse(result(text))
    assert parsed.actions == ()
    assert len(parsed.errors) == 1


def test_text_tags_keeps_valid_tags_next_to_malformed() -> None:
    text = '<send>bad</send> <write_memory>ok</write_memory> <post board="x">'
    parsed = TextTagsCodec(texts()).parse(result(text))
    assert [a.name for a in parsed.actions] == ["write_memory"]
    assert len(parsed.errors) == 2


def test_text_tags_nested_tag_is_raw_body() -> None:
    text = '<send to="b">do <call tool="x">{}</call> now</send>'
    (a,) = TextTagsCodec(texts()).parse(result(text)).actions
    assert a.body == 'do <call tool="x">{}</call> now'


def test_text_tags_no_tags_no_actions() -> None:
    parsed = TextTagsCodec(texts()).parse(result("just thinking <b>bold</b>"))
    assert parsed == parsed.__class__((), ())


def test_text_tags_instructions_and_result_message() -> None:
    codec = TextTagsCodec(texts())
    instr = codec.instructions(SPECS)
    assert "- send_message: Send a message." in instr
    assert '{"type":"object"}' in instr and "{tools}" not in instr
    assert codec.tools_param(SPECS) == ()
    msg = codec.tool_result_message(Action("lookup", {}, "tag0"), "v")
    assert msg == {
        "role": "user",
        "content": '<tool_result tool="lookup">\nv\n</tool_result>',
    }
