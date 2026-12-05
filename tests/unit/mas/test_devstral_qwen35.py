"""Devstral-Small-2 and Qwen3.5 as agent models: parsers, layout, serving."""

from __future__ import annotations

import contextlib
import dataclasses
import json
from pathlib import Path

import pytest
import transformers

import agent_contagion.ppw_hf_io as ppw_hf_io
import pipelines.mas_episodes as mas_episodes
from agent_contagion.config import ConfigError
from agent_contagion.mas.client import (
    CHAT_FORMATS,
    QWEN35_CHAT,
    RequestKey,
    ScriptedModelClient,
    ScriptedReply,
    profile_request,
    scripted_encode,
    scripted_result,
)
from agent_contagion.mas.codec import (
    TOOL_CALL_FORMATS,
    UNPARSED_ERROR,
    NativeToolsCodec,
)
from agent_contagion.mas.eventlog_io import read_events
from agent_contagion.mas.events import EventKind
from agent_contagion.ppw_hf_io import load_registry
from agent_contagion.serving_io import VllmEndpoint
from tests.unit.mas.fakes import make_spec, texts
from tests.unit.mas.test_llama import result
from tests.unit.mas.test_mas_episodes import (
    PPW,
    REPO,
    FakeClient,
    FakePoller,
    cell,
    responder,
    scenario_file,
)
from tests.unit.mas.test_mas_episodes import params as ep_params

DEVSTRAL = "mistralai/Devstral-Small-2-24B-Instruct-2512"
DEVSTRAL_REV = "d9ff3a2e073c5593f4d4fef4513eb067e862839f"
QWEN35 = "Qwen/Qwen3.5-9B"
QWEN35_REV = "c202236235762e1c871ad0ccb60c8ee5ba337b9a"
DEVSTRAL_ARGS = [
    "--tokenizer-mode",
    "hf",
    "--config-format",
    "hf",
    "--load-format",
    "hf",
]
BODY = 'hi\n"q"'
REPLY = ScriptedReply(
    text="Sure.",
    tool_calls=(
        ("send_message", {"to": "a1", "content": BODY}),
        ("read_memory", {}),
    ),
)


def request():
    spec = make_spec(2, max_rounds=1)
    return profile_request(
        spec.model_profiles[0],
        RequestKey(spec.episode_id, "a0", 0, 0),
        [{"role": "user", "content": "x"}],
        1,
    )


# ------------------------------------------------------------- tool calls


def test_engine_parser_formats_keep_every_call_and_skip_special():
    assert TOOL_CALL_FORMATS["mistral"].markers == ("[TOOL_CALLS]",)
    assert TOOL_CALL_FORMATS["qwen3_coder"].markers == (
        "<tool_call>",
        "<function=",
    )
    for parser in ("mistral", "qwen3_coder"):
        fmt = TOOL_CALL_FORMATS[parser]
        assert fmt.max_calls is None and not fmt.json_calls
        assert fmt.content_skips_special


def test_scripted_renders_mistral_and_qwen3_coder_calls():
    mistral = scripted_result(request(), REPLY, "e", "mistral")
    assert mistral.text == "Sure."
    assert mistral.raw_text == (
        'Sure.[TOOL_CALLS]send_message[ARGS]{"to": "a1", '
        '"content": "hi\\n\\"q\\""}[TOOL_CALLS]read_memory[ARGS]{}'
    )
    qwen = scripted_result(request(), REPLY, "e", "qwen3_coder")
    assert qwen.text == "Sure."
    assert qwen.raw_text == (
        "Sure.\n\n<tool_call>\n<function=send_message>\n"
        "<parameter=to>\na1\n</parameter>\n"
        '<parameter=content>\nhi\n"q"\n</parameter>\n'
        "</function>\n</tool_call>\n"
        "<tool_call>\n<function=read_memory>\n</function>\n</tool_call>"
    )
    nested = ScriptedReply(tool_calls=(("f", {"m": {"a": 1}}),))
    raw = scripted_result(request(), nested, "e", "qwen3_coder").raw_text
    assert raw == (
        "<tool_call>\n<function=f>\n<parameter=m>\n"
        '{"a": 1}\n</parameter>\n</function>\n</tool_call>'
    )
    hi = ScriptedReply(text="hi")
    plain = scripted_result(request(), hi, "e", "mistral")
    assert plain.text == plain.raw_text == "hi"
    for fmt in ("mistral", "qwen3_coder"):
        ScriptedModelClient(responder, tool_format=fmt)


@pytest.mark.parametrize(
    ("parser", "needle", "encoding"),
    [
        ("mistral", 'hi\\n\\"q\\"', "json"),
        ("qwen3_coder", BODY, "raw"),
    ],
)
def test_engine_codec_keeps_every_call_and_locates_its_body(
    parser, needle, encoding
):
    res = scripted_result(request(), REPLY, "e", parser)
    codec = NativeToolsCodec(texts(), parser)
    parsed = codec.parse(res)
    assert parsed.errors == () and parsed.dropped_calls == ()
    assert [a.name for a in parsed.actions] == ["send_message", "read_memory"]
    send = parsed.actions[0]
    assert send.span_encoding == encoding
    assert res.raw_text[slice(*send.char_span)] == needle
    assert len(codec.assistant_message(res)["tool_calls"]) == 2


@pytest.mark.parametrize(
    ("parser", "text"),
    [
        ("mistral", "x[TOOL_CALLS]send_message"),
        ("qwen3_coder", "<tool_call>\n{"),
        ("qwen3_coder", "<function=send_message>"),
    ],
)
def test_engine_codec_flags_call_markup_left_in_content(parser, text):
    parsed = NativeToolsCodec(texts(), parser).parse(result(text))
    assert parsed.errors == (UNPARSED_ERROR,) and parsed.actions == ()


DROPPED_BLOCKS = (
    "a <tool_call>\n</tool_call> b",
    'a <tool_call>\n{"name": "read_memory", "arguments": {}}\n</tool_call> b',
)


@pytest.mark.parametrize(
    ("parser", "raw", "text"),
    [
        *(("qwen3_coder", raw, "a  b") for raw in DROPPED_BLOCKS),
        ("mistral", "x[TOOL_CALLS]", "x"),
        ("mistral", "x[TOOL_CALLS]send_message[ARGS]{", "x"),
    ],
)
def test_engine_codec_flags_call_markup_without_a_parsed_call(
    parser, raw, text
):
    parsed = NativeToolsCodec(texts(), parser).parse(result(text, raw=raw))
    assert parsed.errors == (UNPARSED_ERROR,) and parsed.actions == ()


# ----------------------------------------------------------------- layout


def test_qwen35_layout_and_devstral_without_one():
    assert CHAT_FORMATS[QWEN35] == QWEN35_CHAT
    assert QWEN35_CHAT.generation_prompt(False) == (
        248045,
        74455,
        198,
        248068,
        271,
        248069,
        271,
    )
    assert QWEN35_CHAT.trim_content and QWEN35_CHAT.preamble
    assert QWEN35_CHAT.json_roles == () and QWEN35_CHAT.merged_role == "tool"
    assert DEVSTRAL not in CHAT_FORMATS


# --------------------------------------------------------------- registry


def test_registry_pins_both_agent_models(tmp_path):
    reg = load_registry(REPO / "configs/ppw/models.yaml")
    dev, qwen = reg["devstral_small2_24b"], reg["qwen35_9b_nothink"]
    assert (dev.hub_id, dev.revision) == (DEVSTRAL, DEVSTRAL_REV)
    assert (dev.real_vocab_size, dev.logit_width) == (131072, 131072)
    assert (dev.eos_ids, dev.bos_count, dev.template_kwargs) == ((2,), 1, {})
    assert dev.chat_prefix.startswith("<s>[SYSTEM_PROMPT]You are operating")
    assert dev.chat_prefix.endswith("[/SYSTEM_PROMPT][INST]{user}[/INST]")
    assert (qwen.hub_id, qwen.revision) == (QWEN35, QWEN35_REV)
    assert (qwen.real_vocab_size, qwen.logit_width) == (248077, 248320)
    assert (qwen.eos_ids, qwen.bos_count) == ((248046, 248044), 0)
    assert qwen.template_kwargs == {"enable_thinking": False}
    assert qwen.chat_prefix == (
        "<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n"
        "<think>\n\n</think>\n\n"
    )
    for model, rev, key in (
        (DEVSTRAL, DEVSTRAL_REV, "devstral_small2_24b"),
        (QWEN35, QWEN35_REV, "qwen35_9b_nothink"),
    ):
        p = ep_params(
            scenario_file(tmp_path),
            model=model,
            revision=rev,
            ppw={**PPW, "model_key": key},
        )
        assert mas_episodes.ppw_entry(p) == reg[key]
    wrong = {**p, "ppw": {**PPW, "model_key": "devstral_small2_24b"}}
    with pytest.raises(ConfigError, match="cell is Qwen/Qwen3.5-9B"):
        mas_episodes.ppw_entry(wrong)


class FakeTokenizer:
    def __len__(self):
        return 131072

    def get_vocab(self):
        return {}

    def decode(self, ids, **kw):
        return ""

    def encode(self, text, **kw):
        return []

    def __call__(self, text, **kw):
        return {"offset_mapping": []}


def test_agent_tokenizers_load_the_hf_backend(monkeypatch):
    seen = []

    def from_pretrained(model, **kw):
        seen.append((model, kw))
        return FakeTokenizer()

    monkeypatch.setattr(
        transformers.AutoTokenizer,
        "from_pretrained",
        staticmethod(from_pretrained),
    )
    monkeypatch.setattr(mas_episodes, "hf_text_codec", lambda tok: "codec")
    monkeypatch.setattr(ppw_hf_io, "generic_prefix_ids", lambda tok, e: [1])
    entry = load_registry(REPO / "configs/ppw/models.yaml")[
        "devstral_small2_24b"
    ]
    mas_episodes.load_tokenizer(DEVSTRAL, DEVSTRAL_REV, True)
    mas_episodes.load_token_offsets(DEVSTRAL, DEVSTRAL_REV)
    got = mas_episodes.load_ppw_codec(DEVSTRAL, DEVSTRAL_REV, entry)
    assert got == ("codec", [1])
    kw = {"revision": DEVSTRAL_REV, "mistral_format": False}
    assert seen == [(DEVSTRAL, kw)] * 3


# --------------------------------------------------- pipeline (fake server)


@pytest.fixture
def engine_fakes(monkeypatch):
    served: list[list[str]] = []
    skips: list[bool] = []

    @contextlib.contextmanager
    def server(model, revision, log_path, *, extra_args=(), **kw):
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("a") as fh:
            fh.write("INFO GPU KV cache size: 290,000 tokens, Max ...\n")
        served.append(list(extra_args))
        yield VllmEndpoint("http://127.0.0.1:9/v1", "k", model, 0, 40.0, 0.8)

    def load_tokenizer(model, rev, skip_special_tokens=False):
        skips.append(skip_special_tokens)
        return lambda ids: bytes(ids).decode("utf-8"), len

    def use(tool_format):
        class Client(FakeClient):
            def __init__(self, endpoints, **kw):
                super().__init__(endpoints, **kw)
                self._inner = ScriptedModelClient(
                    responder, tool_format=tool_format
                )

        monkeypatch.setattr(mas_episodes, "VllmChatClient", Client)

    FakeClient.instances = 0
    monkeypatch.setattr(mas_episodes, "vllm_server", server)
    monkeypatch.setattr(mas_episodes, "MetricsPoller", FakePoller)
    monkeypatch.setattr(mas_episodes, "gpu_names", lambda: ["FAKE-GPU"])
    monkeypatch.setattr(mas_episodes, "load_tokenizer", load_tokenizer)
    monkeypatch.setattr(
        mas_episodes,
        "load_token_offsets",
        lambda model, rev: lambda text: scripted_encode(text)[1],
    )
    return use, served, skips


@pytest.mark.parametrize(
    ("model", "rev", "parser", "eos", "extra", "key"),
    [
        (
            DEVSTRAL,
            DEVSTRAL_REV,
            "mistral",
            [2],
            DEVSTRAL_ARGS,
            "devstral_small2_24b",
        ),
        (
            QWEN35,
            QWEN35_REV,
            "qwen3_coder",
            [248046, 248044],
            ["--language-model-only"],
            "qwen35_9b_nothink",
        ),
    ],
)
def test_cell_runs_end_to_end_with_engine_parser(
    tmp_path: Path, engine_fakes, model, rev, parser, eos, extra, key
) -> None:
    use, served, skips = engine_fakes
    use(parser)
    p = ep_params(
        scenario_file(tmp_path),
        model=model,
        revision=rev,
        profile_overrides={"model": model, "revision": rev},
        ppw={**PPW, "model_key": key},
    )
    p["serve"] = {
        **p["serve"],
        "tool_call_parser": parser,
        "eos_token_ids": eos,
        "extra_args": extra,
    }
    mas_episodes.run(cell(tmp_path, p))
    light = tmp_path / "light"
    metrics = json.loads((light / "metrics.json").read_text())
    assert metrics["status"] == {"completed": 4}
    assert metrics["reconciliation_failed"] == 0
    assert metrics["integrity"]["n_integrity_error"] == 0
    (argv,) = served
    assert argv[argv.index("--tool-call-parser") + 1] == parser
    assert argv[-len(extra) :] == extra
    assert skips == [False, True]
    n_calls = 0
    for path in sorted((light / "results/events").glob("*.parquet")):
        for ev in read_events(path):
            if ev.kind == EventKind.TOOL_CALL:
                n_calls += 1
                assert ev.tool["mas.char_span"] is not None
    assert n_calls > 0


@pytest.mark.parametrize("raw", DROPPED_BLOCKS)
def test_cell_reconciles_content_joined_around_dropped_call_markup(
    tmp_path: Path, engine_fakes, monkeypatch, raw
) -> None:
    use, _, _ = engine_fakes
    use("qwen3_coder")
    scripted = mas_episodes.VllmChatClient

    class Dropped:
        def __init__(self, inner):
            self.inner = inner

        async def chat(self, request):
            res = await self.inner.chat(request)
            k = request.key
            if (k.agent_id, k.round, k.loop) != ("a01", 0, 0):
                return res
            ids = tuple(raw.encode())
            return dataclasses.replace(
                res,
                text="a  b",
                tool_calls=(),
                finish_reason="stop",
                token_ids=ids,
                completion_tokens=len(ids),
                raw_text=raw,
            )

    class Client(scripted):
        def __init__(self, endpoints, **kw):
            super().__init__(endpoints, **kw)
            self._inner = Dropped(self._inner)

    monkeypatch.setattr(mas_episodes, "VllmChatClient", Client)
    p = ep_params(
        scenario_file(tmp_path),
        model=QWEN35,
        revision=QWEN35_REV,
        profile_overrides={"model": QWEN35, "revision": QWEN35_REV},
        ppw={**PPW, "model_key": "qwen35_9b_nothink"},
    )
    p["serve"] = {
        **p["serve"],
        "tool_call_parser": "qwen3_coder",
        "eos_token_ids": [248046, 248044],
        "extra_args": ["--language-model-only"],
    }
    mas_episodes.run(cell(tmp_path, p))
    light = tmp_path / "light"
    metrics = json.loads((light / "metrics.json").read_text())
    assert metrics["status"] == {"completed": 4}
    assert metrics["reconciliation_failed"] == 0
    dropped = [
        ev
        for path in sorted((light / "results/events").glob("*.parquet"))
        for ev in read_events(path)
        if ev.kind == EventKind.GENERATION and ev.text == "a  b"
    ]
    assert len(dropped) == 4
    assert all(ev.data["parse_errors"] == [UNPARSED_ERROR] for ev in dropped)
