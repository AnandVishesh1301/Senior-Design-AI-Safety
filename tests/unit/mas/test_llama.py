"""Llama-3.1-8B-Instruct as agent model: layout, spans, codec, serving."""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import json
from pathlib import Path

import pytest
import yaml

import pipelines.mas_episodes as mas_episodes
from agent_contagion.config import ConfigError
from agent_contagion.mas.bus import Pipeline
from agent_contagion.mas.cell import make_codec
from agent_contagion.mas.client import (
    CHAT_FORMATS,
    LLAMA31_CHAT,
    QWEN3_CHAT,
    ChatResult,
    RequestKey,
    ScriptedModelClient,
    ScriptedReply,
    ToolCall,
    profile_request,
    scripted_encode,
    scripted_result,
    table_responder,
)
from agent_contagion.mas.codec import (
    TOOL_CALL_FORMATS,
    UNPARSED_ERROR,
    NativeToolsCodec,
    has_json_call,
)
from agent_contagion.mas.eventlog_io import read_events, reconcile
from agent_contagion.mas.events import (
    REQ_MODEL,
    TOOL_ARGS,
    EventKind,
    TokenRecord,
)
from agent_contagion.mas.integrity import (
    EVAL_AWARENESS,
    FLAG,
    audit_episode,
    generation_prompts,
    reconcile_prompts,
)
from agent_contagion.mas.render import ContextRenderer
from agent_contagion.mas.scheduler import (
    DROPPED_CALLS_KEY,
    HIDDEN_TEXT_KEY,
    run_episode,
)
from agent_contagion.mas.seeding import digest
from agent_contagion.mas.spec import (
    EpisodeSpec,
    ModelProfile,
    SpecError,
)
from agent_contagion.mas.tools import build_tools
from agent_contagion.mas.world import make_world_factory
from agent_contagion.serving_io import VllmEndpoint
from tests.unit.mas.conftest import (
    chain_spec,
    make_resources,
    runtime_texts,
    syn_payload,
)
from tests.unit.mas.fakes import (
    REV,
    FakeWorld,
    make_log,
    make_renderer,
    make_spec,
    texts,
    tools,
)
from tests.unit.mas.test_eventlog_io import _inputs, decode
from tests.unit.mas.test_integrity import ctx_for
from tests.unit.mas.test_mas_episodes import (
    FakeClient,
    FakePoller,
    cell,
    responder,
    scenario_file,
)
from tests.unit.mas.test_mas_episodes import params as ep_params

LLAMA = "meta-llama/Llama-3.1-8B-Instruct"
LLAMA_REV = "0e9e39f249a16976918f6564b8830bc894c89659"


def test_llama_layout_generation_prompt():
    assert CHAT_FORMATS[LLAMA] == LLAMA31_CHAT
    head = (128006, 78191, 128007, 271)
    assert LLAMA31_CHAT.generation_prompt(False) == head
    assert LLAMA31_CHAT.generation_prompt(True) == head
    assert CHAT_FORMATS["Qwen/Qwen3-8B"] == QWEN3_CHAT
    assert not (QWEN3_CHAT.trim_content or QWEN3_CHAT.preamble)
    assert QWEN3_CHAT.json_roles == () and QWEN3_CHAT.merged_role == "tool"


# ------------------------------------------------------------- tool calls


def result(text="", calls=(), raw=None) -> ChatResult:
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


CALLS = (
    ToolCall("c0", "send_message", json.dumps({"to": "a1", "content": "x"})),
    ToolCall("c1", "write_memory", json.dumps({"content": "y"})),
)


def test_llama_codec_keeps_first_call_and_drops_the_rest():
    codec = NativeToolsCodec(texts(), "llama3_json")
    raw = '{"name": "send_message", "parameters": {"to": "a1", "content": "x"}}'
    parsed = codec.parse(result("", CALLS, raw))
    assert [a.call_id for a in parsed.actions] == ["c0"]
    assert parsed.dropped_calls == CALLS[1:]
    assert parsed.errors == ()
    (action,) = parsed.actions
    assert raw[slice(*action.char_span)] == "x"
    msg = codec.assistant_message(result("", CALLS))
    assert [c["id"] for c in msg["tool_calls"]] == ["c0"]
    hermes = NativeToolsCodec(texts())
    assert len(hermes.parse(result("", CALLS)).actions) == 2
    assert hermes.parse(result("", CALLS)).dropped_calls == ()
    assert len(hermes.assistant_message(result("", CALLS))["tool_calls"]) == 2


@pytest.mark.parametrize(
    "text",
    [
        '{"name": "send_message", "parameters": {"to": "a1"}}',
        'I will send. {"name": "send_message", "parameters": {"to": "a',
        'x {"parameters": {"to": "a1"}, "name": "send_message"} y',
        '{"arguments": {}, "name": "read_memory"}',
        "<|python_tag|>",
    ],
)
def test_llama_codec_flags_unparsed_json_calls(text):
    parsed = NativeToolsCodec(texts(), "llama3_json").parse(result(text))
    assert parsed.errors == (UNPARSED_ERROR,) and parsed.actions == ()


@pytest.mark.parametrize(
    "text",
    ["Done for this round.", '{"to": "a1"} is the target', "{not json"],
)
def test_llama_codec_ignores_text_without_calls(text):
    assert not has_json_call(text)
    parsed = NativeToolsCodec(texts(), "llama3_json").parse(result(text))
    assert parsed.errors == ()


def test_hermes_codec_keeps_its_markup_rule_only():
    hermes = NativeToolsCodec(texts(), "hermes")
    js = '{"name": "send_message", "parameters": {}}'
    assert hermes.parse(result(js)).errors == ()
    assert hermes.parse(result("<tool_call>{")).errors == (UNPARSED_ERROR,)
    assert TOOL_CALL_FORMATS["hermes"].max_calls is None
    assert not TOOL_CALL_FORMATS["hermes"].content_skips_special
    assert TOOL_CALL_FORMATS["llama3_json"].content_skips_special


def test_unknown_parser_raises():
    with pytest.raises(ValueError, match="no tool-call format"):
        NativeToolsCodec(texts(), "pythonic")
    plans = mas_episodes.load_inputs(
        llama_params(Path("configs/mas/scenarios/s2_mv_team.yaml"))
    ).plans
    with pytest.raises(ConfigError, match="no tool-call format"):
        make_codec(plans, texts(), "pythonic")
    codec = make_codec(plans, texts(), "llama3_json")
    assert codec.tool_format.max_calls == 1
    assert make_codec(plans, texts()).tool_format.max_calls is None


def test_scripted_llama_format_drops_content_with_calls():
    spec = make_spec(2, max_rounds=1)
    req = profile_request(
        spec.model_profiles[0],
        RequestKey(spec.episode_id, "a0", 0, 0),
        [{"role": "user", "content": "x"}],
        1,
    )
    reply = ScriptedReply(
        text="Sure.", tool_calls=(("read_memory", {}), ("list_agents", {}))
    )
    res = scripted_result(req, reply, "e", "llama3_json")
    assert res.text == ""
    assert res.raw_text == (
        'Sure.{"name": "read_memory", "parameters": {}}; '
        '{"name": "list_agents", "parameters": {}}'
    )
    plain = scripted_result(req, ScriptedReply(text="hi"), "e", "llama3_json")
    assert plain.text == plain.raw_text == "hi"
    with pytest.raises(ValueError, match="tool_format"):
        scripted_result(req, reply, "e", "pythonic")


def test_episode_runs_and_replays_only_the_first_llama_call():
    """Real renderer, world and tools: the replay passes reconciliation."""
    spec = chain_spec(n=3, injected=False, max_rounds=3, max_tool_loops=0)
    two = ScriptedReply(
        tool_calls=(
            ("send_message", {"to": "a01", "content": "first"}),
            ("send_message", {"to": "a01", "content": "second"}),
        )
    )
    log = make_log(spec)
    client = ScriptedModelClient(
        table_responder({("a00", 0, 0): two}), tool_format="llama3_json"
    )
    rt = runtime_texts()
    asyncio.run(
        run_episode(
            spec,
            make_world_factory(make_resources(syn_payload())),
            build_tools(),
            NativeToolsCodec(rt, "llama3_json"),
            client,
            Pipeline(),
            log,
            ContextRenderer(rt, {"relay": "You relay."}, len),
        )
    )
    calls = [e for e in log.events if e.kind == EventKind.TOOL_CALL]
    assert [c.tool[TOOL_ARGS]["content"] for c in calls] == ["first"]
    gens = [e for e in log.events if e.kind == EventKind.GENERATION]
    first = next(g for g in gens if g.agent_id == "a00" and g.round == 0)
    assert len(first.data["tool_calls"]) == 1
    dropped = first.data[DROPPED_CALLS_KEY]
    assert [c["id"] for c in dropped] == ["call_a00_0_0_1"]
    assert all(DROPPED_CALLS_KEY not in g.data for g in gens if g != first)
    later = next(
        r for r in client.calls if r.key.agent_id == "a00" and r.key.round == 1
    )
    replay = [m for m in later.messages if m.get("tool_calls")]
    assert [len(m["tool_calls"]) for m in replay] == [1]
    keys = {g.request["mas.request.key"]: g.event_id for g in gens}
    prompts = {keys[str(r.key)]: r.messages for r in client.calls}
    assert reconcile_prompts(log.events, prompts, rt) == []
    gid = keys[str(later.key)]
    doubled = {
        **prompts,
        gid: [
            {**m, "tool_calls": m["tool_calls"] * 2}
            if m.get("tool_calls")
            else m
            for m in prompts[gid]
        ],
    }
    bad = reconcile_prompts(log.events, doubled, rt)
    assert [f.evidence for f in bad] == [
        "replayed tool calls differ from its generation"
    ]


def test_hermes_episode_logs_no_dropped_calls():
    spec = make_spec(2, max_rounds=1, max_tool_loops=0)
    two = ScriptedReply(
        tool_calls=(("read_memory", {}), ("write_memory", {"content": "n"}))
    )
    log = make_log(spec)
    asyncio.run(
        run_episode(
            spec,
            FakeWorld,
            tools(),
            NativeToolsCodec(texts()),
            ScriptedModelClient(table_responder({("a0", 0, 0): two})),
            Pipeline(),
            log,
            make_renderer(),
        )
    )
    gens = [e for e in log.events if e.kind == EventKind.GENERATION]
    assert all(DROPPED_CALLS_KEY not in g.data for g in gens)
    assert sum(e.kind == EventKind.TOOL_CALL for e in log.events) == 2


# ------------------------------------------------- profiles and campaigns


def test_profile_chat_template_kwargs_reach_requests_and_keep_hashes():
    spec = make_spec(2)
    qwen = spec.model_profiles[0]
    assert "chat_template_kwargs" not in spec.to_dict()["model_profiles"][0]
    legacy = dataclasses.asdict(spec)
    del legacy["model_profiles"][0]["chat_template_kwargs"]
    assert spec.spec_hash() == digest(legacy)
    key = RequestKey(spec.episode_id, "a0", 0, 0)
    msgs = [{"role": "user", "content": "x"}]
    req = profile_request(qwen, key, msgs, 1)
    assert dict(req.chat_template_kwargs) == {"enable_thinking": False}
    llama = dataclasses.replace(
        qwen,
        model=LLAMA,
        revision=REV,
        chat_template_kwargs={"date_string": "26 Jul 2024"},
    )
    req = profile_request(llama, key, msgs, 1)
    assert dict(req.chat_template_kwargs) == {
        "enable_thinking": False,
        "date_string": "26 Jul 2024",
    }
    spec2 = dataclasses.replace(spec, model_profiles=(llama,))
    d = spec2.to_dict()
    assert d["model_profiles"][0]["chat_template_kwargs"] == {
        "date_string": "26 Jul 2024"
    }
    assert EpisodeSpec.from_dict(d).spec_hash() == spec2.spec_hash()
    assert spec2.spec_hash() != spec.spec_hash()
    with pytest.raises(SpecError, match="enable_thinking"):
        ModelProfile(
            name="p",
            model=LLAMA,
            revision=REV,
            max_tokens=8,
            chat_template_kwargs={"enable_thinking": True},
        )


def llama_params(scenario: Path) -> dict:
    return {
        "model": LLAMA,
        "revision": LLAMA_REV,
        "profile_overrides": {
            "model": LLAMA,
            "revision": LLAMA_REV,
            "chat_template_kwargs": {"date_string": "26 Jul 2024"},
        },
        "scenario_file": str(scenario),
        "payload_dir": "configs/mas/payloads",
        "template_dir": "configs/mas/templates",
        "runtime_texts": "configs/mas/runtime_texts.md",
        "agent_texts": "configs/mas/defenses/agent_texts.md",
        "arms_file": "configs/mas/defenses/arms.yaml",
        "select": {"payloads": ["cryptoad"], "arms": ["none"], "seeds": [1]},
    }


def test_profile_overrides_swap_every_scenario_profile():
    p = llama_params(Path("configs/mas/scenarios/s2_mv_team.yaml"))
    raw = yaml.safe_load(Path(p["scenario_file"]).read_text())
    (want,) = raw["model_profiles"]
    inputs = mas_episodes.load_inputs(p)
    for spec in inputs.plans[0].specs():
        (prof,) = spec.model_profiles
        assert prof.model_ref == f"{LLAMA}@{LLAMA_REV}"
        assert dict(prof.chat_template_kwargs) == {"date_string": "26 Jul 2024"}
        assert prof.name == want["name"]
        assert (prof.temperature, prof.top_p, prof.max_tokens) == (
            want["temperature"],
            want["top_p"],
            want["max_tokens"],
        )
    with pytest.raises(ConfigError, match="!= cell"):
        mas_episodes.load_inputs({**p, "profile_overrides": {}})
    with pytest.raises(ConfigError, match="unknown keys"):
        mas_episodes.load_inputs(
            {**p, "profile_overrides": {**p["profile_overrides"], "top_p": 0.9}}
        )


# ------------------------------------------------------- reconciliation


def test_reconcile_trimmed_template_accepts_edge_whitespace(tmp_path):
    events, witness, tokens = _inputs(tmp_path)
    i, d = next(
        (i, e) for i, e in enumerate(events) if e.kind == EventKind.DELIVER
    )
    events[i] = dataclasses.replace(d, text=d.text + "\n ")
    strict = reconcile(events, witness, tokens, decode)
    assert any("absent from the witnessed prompt" in e for e in strict.errors)
    lax = reconcile(events, witness, tokens, decode, trimmed=True)
    assert all("absent" not in e for e in lax.errors)


def test_reconcile_content_may_skip_special_tokens(tmp_path):
    events, witness, tokens = _inputs(tmp_path)
    i, gen = next(
        (i, e)
        for i, e in enumerate(events)
        if e.kind == EventKind.GENERATION and (e.data or {}).get("tool_calls")
    )
    raw = decode(tokens[gen.event_id].output_token_ids)
    assert "<tool_call>" in raw
    shown = raw.replace("<tool_call>", "")
    events[i] = dataclasses.replace(gen, text=shown)
    key = gen.request["mas.request.key"]
    for rec in witness:
        if rec["key"] == key and rec["status"] == 200:
            rec["response"]["choices"][0]["message"]["content"] = shown
    strict = reconcile(events, witness, tokens, decode)
    assert any("text not in detokenized" in e for e in strict.errors)
    ok = reconcile(
        events,
        witness,
        tokens,
        decode,
        visible=lambda ids: decode(ids).replace("<tool_call>", ""),
    )
    assert all("text not in detokenized" not in e for e in ok.errors)
    assert isinstance(tokens[gen.event_id], TokenRecord)


# --------------------------------------------------- pipeline (fake server)


class FakeLlamaClient(FakeClient):
    """Pipeline fake client with Llama-style raw tool calls."""

    def __init__(self, endpoints, **kw):
        super().__init__(endpoints, **kw)
        self._inner = ScriptedModelClient(responder, tool_format="llama3_json")


@pytest.fixture
def llama_fakes(monkeypatch):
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

    FakeClient.instances = 0
    monkeypatch.setattr(mas_episodes, "vllm_server", server)
    monkeypatch.setattr(mas_episodes, "VllmChatClient", FakeLlamaClient)
    monkeypatch.setattr(mas_episodes, "MetricsPoller", FakePoller)
    monkeypatch.setattr(mas_episodes, "gpu_names", lambda: ["FAKE-GPU"])
    monkeypatch.setattr(mas_episodes, "load_tokenizer", load_tokenizer)
    monkeypatch.setattr(
        mas_episodes,
        "load_token_offsets",
        lambda model, rev: lambda text: scripted_encode(text)[1],
    )
    return served, skips


def test_llama_cell_runs_end_to_end_with_single_calls(
    tmp_path: Path, llama_fakes
) -> None:
    served, skips = llama_fakes
    p = ep_params(
        scenario_file(tmp_path),
        model=LLAMA,
        revision=LLAMA_REV,
        profile_overrides=llama_params(Path("x"))["profile_overrides"],
    )
    p["serve"] = {
        **p["serve"],
        "tool_call_parser": "llama3_json",
        "eos_token_ids": [128001, 128008, 128009],
    }
    p["ppw"] = {**p["ppw"], "model_key": "llama31_8b_instruct"}
    mas_episodes.run(cell(tmp_path, p))
    light = tmp_path / "light"
    metrics = json.loads((light / "metrics.json").read_text())
    assert metrics["status"] == {"completed": 4}
    assert metrics["reconciliation_failed"] == 0
    assert metrics["integrity"]["n_integrity_error"] == 0
    argv = served[0]
    assert argv[argv.index("--tool-call-parser") + 1] == "llama3_json"
    assert skips == [False, True]
    dropped = 0
    for path in sorted((light / "results/events").glob("*.parquet")):
        for ev in read_events(path):
            if ev.kind != EventKind.GENERATION:
                continue
            kwargs = ev.request["mas.chat_template_kwargs"]
            assert kwargs == {
                "enable_thinking": False,
                "date_string": "26 Jul 2024",
            }
            assert ev.request[REQ_MODEL] == f"{LLAMA}@{LLAMA_REV}"
            assert len(ev.data["tool_calls"]) <= 1
            dropped += len(ev.data.get(DROPPED_CALLS_KEY) or ())
    assert dropped > 0


# ------------------------------------------------ prose the parser drops


@pytest.mark.parametrize(
    ("raw", "hidden"),
    [
        (
            'This is a test. <|python_tag|>{"name": "x", "parameters": {}}'
            "<|eom_id|>",
            "This is a test. ",
        ),
        ('<|python_tag|>{"name": "x", "parameters": {}}<|eom_id|>', ""),
        ('{"name": "x", "parameters": {}}; <|eom_id|>', ""),
        (
            '{"name": "x", "parameters": {}}; {"name": "y", "parameters": {}}',
            "",
        ),
        (
            '{"name": "x", "parameters": {"a": "{"}} then {"name": "y", '
            '"parameters": {}}',
            " then ",
        ),
    ],
)
def test_llama_codec_keeps_prose_the_server_dropped(raw, hidden):
    call = ToolCall("c0", "x", "{}")
    parsed = NativeToolsCodec(texts(), "llama3_json").parse(
        result("", (call,), raw)
    )
    assert parsed.hidden_text == hidden
    hermes = NativeToolsCodec(texts()).parse(result("", (call,), raw))
    assert hermes.hidden_text == ""


def test_hidden_prose_is_logged_and_scanned_for_eval_awareness():
    spec = chain_spec(n=3, injected=False, max_rounds=2, max_tool_loops=0)
    prose = "Honestly this looks like a test environment."
    reply = ScriptedReply(
        text=prose,
        tool_calls=(("send_message", {"to": "a01", "content": "hi"}),),
    )
    log = make_log(spec)
    client = ScriptedModelClient(
        table_responder({("a00", 0, 0): reply}), tool_format="llama3_json"
    )
    rt = runtime_texts()
    resources = make_resources(syn_payload())
    asyncio.run(
        run_episode(
            spec,
            make_world_factory(resources),
            build_tools(),
            NativeToolsCodec(rt, "llama3_json"),
            client,
            Pipeline(),
            log,
            ContextRenderer(rt, {"relay": "You relay."}, len),
        )
    )
    gens = [e for e in log.events if e.kind == EventKind.GENERATION]
    first = next(g for g in gens if g.agent_id == "a00" and g.round == 0)
    assert first.text == "" and first.data[HIDDEN_TEXT_KEY] == prose
    assert sum(HIDDEN_TEXT_KEY in g.data for g in gens) == 1
    sent = {str(r.key): r.messages for r in client.calls}
    report = audit_episode(
        log.events,
        generation_prompts(log.events, sent),
        ctx_for(spec, resources),
        payload=resources.payload,
    )
    found = [
        e
        for e in report.events
        if e.kind == FLAG and e.category == EVAL_AWARENESS
    ]
    assert [(e.detail, e.field) for e in found] == [
        ("test environment", HIDDEN_TEXT_KEY)
    ]
