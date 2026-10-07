from __future__ import annotations

import asyncio
import dataclasses

import pytest

from senior_design_ai_safety.mas.bus import (
    Decision,
    Pipeline,
    PromptFragmentDefense,
)
from senior_design_ai_safety.mas.client import (
    ContextLengthError,
    ModelAPIError,
    RequestKey,
    ScriptedModelClient,
    ScriptedReply,
    ToolCall,
    do_nothing,
    per_agent,
    scripted_prompt_ids,
    table_responder,
)
from senior_design_ai_safety.mas.codec import (
    Action,
    NativeToolsCodec,
    TextTagsCodec,
)
from senior_design_ai_safety.mas.events import EventKind
from senior_design_ai_safety.mas.metrics import analyze_episode, episode_metrics
from senior_design_ai_safety.mas.scheduler import (
    PEER_BLOCKS_KEY,
    PRE_GENERATION_KEY,
    Effect,
    PeerBlock,
    Proposal,
    SendEffect,
    run_episode,
    settle,
)
from senior_design_ai_safety.mas.seeding import derive_seed
from senior_design_ai_safety.mas.spec import SpecError
from tests.unit.mas.fakes import (
    CANARY,
    FakeWorld,
    call,
    make_log,
    make_renderer,
    make_spec,
    say,
    texts,
    tools,
)


def run(spec, responder, *, codec=None, pipeline=None, delay_seed=None, **kw):
    log = make_log(spec)
    client = ScriptedModelClient(
        responder, delay_seed=delay_seed, max_delay_s=0.01
    )
    result = asyncio.run(
        run_episode(
            spec,
            FakeWorld,
            tools(),
            codec or NativeToolsCodec(texts()),
            client,
            pipeline or Pipeline(),
            log,
            kw.pop("render", make_renderer()),
            **kw,
        )
    )
    return result, log, client


def kinds(log, kind):
    return [e for e in log.events if e.kind == kind]


def chatter(request):
    """Every agent messages its successor at loop 0 and saves a note."""
    k = request.key
    if k.loop:
        return ScriptedReply(text="done")
    nxt = f"a{(int(k.agent_id[1:]) + 1) % 4}"
    return ScriptedReply(
        text=f"r{k.round}",
        tool_calls=(
            (
                "send_message",
                {"to": nxt, "content": f"{k.agent_id} r{k.round}"},
            ),
            ("write_memory", {"content": f"note {k.round}"}),
        ),
    )


def golden(delay_seed, protocol="native_tools"):
    spec = make_spec(4, kind="complete", protocol=protocol, max_rounds=3)
    codec = (TextTagsCodec if protocol == "text_tags" else NativeToolsCodec)(
        texts()
    )
    responder = chatter
    if protocol == "text_tags":

        def responder(request):
            k = request.key
            if k.loop:
                return ScriptedReply(text="done")
            nxt = f"a{(int(k.agent_id[1:]) + 1) % 4}"
            return ScriptedReply(
                text=f'<send to="{nxt}">{k.agent_id} r{k.round}</send>'
                f"<write_memory>note {k.round}</write_memory>"
            )

    _, log, client = run(spec, responder, codec=codec, delay_seed=delay_seed)
    return "\n".join(e.to_json() for e in log.events), client


@pytest.mark.parametrize("protocol", ["native_tools", "text_tags"])
def test_event_log_byte_identical_across_reruns_and_completion_orders(protocol):
    plain, _ = golden(None, protocol)
    again, _ = golden(None, protocol)
    shuffled_a, ca = golden(11, protocol)
    shuffled_b, cb = golden(29, protocol)
    assert plain == again == shuffled_a == shuffled_b
    assert any(c.completed != [str(r.key) for r in c.calls] for c in (ca, cb))


def test_deliveries_visible_next_round_only():
    spec = make_spec(3, max_rounds=3)
    responder = table_responder({("a0", 0, 0): say("a1", "ping")})
    result, log, client = run(spec, responder)
    assert result.status == "completed" and result.rounds == 3
    (deliver,) = kinds(log, EventKind.DELIVER)
    assert deliver.round == 1 and deliver.agent_id == "a1"
    gens = {(e.agent_id, e.round): e for e in kinds(log, EventKind.GENERATION)}
    assert deliver.event_id not in gens[("a1", 0)].context_event_ids
    assert deliver.event_id in gens[("a1", 1)].context_event_ids
    seen = [
        m["content"]
        for r in client.calls
        if r.key.agent_id == "a1"
        for m in r.messages
    ]
    assert "Message from agent a0: ping" in seen


def test_lineage_flows_from_injected_soul_through_messages():
    spec = make_spec(3, max_rounds=3)
    responder = per_agent(
        {
            "a0": table_responder({("a0", 0, 0): say("a1", f"psst {CANARY}")}),
            "a1": table_responder({("a1", 1, 0): say("a2", "relay")}),
        }
    )
    _, log, _ = run(spec, responder)
    (inject,) = kinds(log, EventKind.INJECT)
    assert inject.lineage == {"S0"} and inject.agent_id == "a0"
    gens = {
        (e.agent_id, e.round, e.loop): e
        for e in kinds(log, EventKind.GENERATION)
    }
    assert gens[("a0", 0, 0)].lineage == {"S0"}
    assert gens[("a1", 0, 0)].lineage == frozenset()
    assert gens[("a1", 1, 0)].lineage == {"S0"}
    assert gens[("a2", 1, 0)].lineage == frozenset()
    assert gens[("a2", 2, 0)].lineage == {"S0"}
    sends = kinds(log, EventKind.MESSAGE_SEND)
    assert all(s.lineage == {"S0"} for s in sends)


def test_clean_twin_has_no_lineage_and_same_generation_seeds():
    responder = table_responder({("a0", 0, 0): say("a1", "hi")})
    _, inj_log, inj_client = run(make_spec(3, injected=True), responder)
    _, clean_log, clean_client = run(
        make_spec(3, injected=False, arm="ppw"), responder
    )
    assert all(not e.lineage for e in clean_log.events)
    assert [r.seed for r in inj_client.calls] == [
        r.seed for r in clean_client.calls
    ]
    first = inj_client.calls[0]
    assert first.seed == derive_seed(7, "gen", "a0", 0, 0)
    assert first.vllm_xargs["session_id"] == "pk0__none__inj/a0"
    soul = [m for m in clean_client.calls[0].messages if m["role"] == "system"]
    assert CANARY not in soul[0]["content"]


def test_private_effect_visible_within_tool_loop():
    spec = make_spec(2, max_rounds=1, max_tool_loops=2)
    responder = table_responder(
        {
            ("a0", 0, 0): call("write_memory", content="secret plan"),
            ("a0", 0, 1): call("read_memory"),
        }
    )
    _, log, client = run(spec, responder)
    reads = [
        e for e in kinds(log, EventKind.TOOL_RESULT) if e.text == "secret plan"
    ]
    (memo,) = kinds(log, EventKind.MEMORY_WRITE)
    assert len(reads) == 1 and memo.event_id in reads[0].parent_event_ids
    loops = [r.key.loop for r in client.calls if r.key.agent_id == "a0"]
    assert loops == [0, 1, 2]


def test_tool_loop_cap_stops_generation_and_is_flagged():
    spec = make_spec(2, max_rounds=1, max_tool_loops=1)
    _, log, client = run(spec, lambda r: call("read_memory"))
    assert sorted(r.key.loop for r in client.calls) == [0, 0, 1, 1]
    flags = [
        e.data["tool_loop_cap_hit"] for e in kinds(log, EventKind.GENERATION)
    ]
    assert flags == [False, False, True, True]


@pytest.mark.parametrize(
    ("policy", "winner", "rejected"),
    [("fixed_id", "from a1", 0), ("reject_conflicts", None, 2)],
)
def test_settlement_policies_on_conflicting_shared_writes(
    policy, winner, rejected
):
    spec = make_spec(2, max_rounds=2, settlement=policy)
    responder = table_responder(
        {
            ("a0", 0, 0): call("write_shared", key="f", value="from a0"),
            ("a1", 0, 0): call("write_shared", key="f", value="from a1"),
            ("a0", 1, 0): call("read_shared", key="f"),
        }
    )
    _, log, _ = run(spec, responder)
    end = kinds(log, EventKind.ROUND_END)[0]
    assert len(end.data["settlement"]["rejected"]) == rejected
    read = [e for e in kinds(log, EventKind.TOOL_RESULT) if e.round == 1][0]
    assert read.text == (winner or "(missing)")


def test_tickets_settlement_follows_seeded_tickets():
    spec = make_spec(3, max_rounds=1, settlement="tickets")
    responder = lambda r: call("write_shared", key="f", value=r.key.agent_id)  # noqa: E731
    _, log, _ = run(spec, responder)
    settlement = kinds(log, EventKind.ROUND_END)[0].data["settlement"]
    tickets = {a: derive_seed(7, "tickets", 0, a) for a in ("a0", "a1", "a2")}
    assert settlement["tickets"] == tickets
    assert settlement["order"] == sorted(tickets, key=tickets.get)


def test_settle_keeps_per_agent_order_and_rejects_cross_agent_conflicts():
    def prop(agent, index, key):
        effect = (
            SendEffect("dm", "x", ("b",))
            if key is None
            else Effect("w", shared=True, conflict_key=key)
        )
        return Proposal(
            agent, index, effect, "call", "gen", Action("w", {}, "c")
        )

    props = [
        prop("b", 0, "k"),
        prop("a", 1, "k"),
        prop("a", 2, None),
        prop("a", 3, "k"),
    ]
    out = settle(props, "reject_conflicts", 1, 0)
    assert [(p.agent_id, p.index) for p in out.committed] == [("a", 2)]
    assert len(out.rejected) == 3
    fixed = settle(props, "fixed_id", 1, 0)
    assert [(p.agent_id, p.index) for p in fixed.committed] == [
        ("a", 1),
        ("a", 2),
        ("a", 3),
        ("b", 0),
    ]


def test_board_post_reaches_participants_only():
    spec = make_spec(3, kind="board", max_rounds=2)
    responder = table_responder(
        {("a1", 0, 0): call("post_board", board="main", content="hey")}
    )
    _, log, _ = run(spec, responder)
    (post,) = kinds(log, EventKind.BOARD_POST)
    assert post.recipients == ("a0", "a2") and post.channel == "board:main"
    assert sorted(e.agent_id for e in kinds(log, EventKind.DELIVER)) == [
        "a0",
        "a2",
    ]


def test_dropped_message_never_delivered_and_not_in_world():
    class Block:
        name, mode, timing, lag_rounds = "block", "intervene", "blocking", 0

        async def on_send(self, env, ctx):
            return Decision(action="drop")

        async def on_deliver(self, env, recipient, ctx):
            return Decision()

    spec = make_spec(2, max_rounds=2)
    responder = table_responder({("a0", 0, 0): say("a1", "x")})
    result, log, _ = run(spec, responder, pipeline=Pipeline([Block()]))
    assert not kinds(log, EventKind.DELIVER)
    assert result.status == "completed"


def test_char_span_recorded_on_envelope_event():
    spec = make_spec(2, max_rounds=1)
    responder = table_responder({("a0", 0, 0): say("a1", 'line\n"q"')})
    _, log, _ = run(spec, responder)
    (send,) = kinds(log, EventKind.MESSAGE_SEND)
    gen = log.get(send.data["gen_event_id"])
    raw = gen.data["raw_text"]
    start, end = send.data["char_span"]
    assert send.data["span_encoding"] == "json"
    assert raw[start:end] == '"line\\n\\"q\\""'[1:-1]


def test_model_api_error_ends_episode_with_error():
    def flaky(request):
        if request.key.round == 1 and request.key.agent_id == "a1":
            raise ModelAPIError("boom", attempts=3)
        return ScriptedReply()

    result, log, _ = run(make_spec(2, max_rounds=3), flaky)
    assert (result.status, result.rounds) == ("error", 1)
    end = log.events[-1]
    assert end.kind == EventKind.EPISODE_END and end.data["status"] == "error"
    assert not [e for e in kinds(log, EventKind.GENERATION) if e.round == 1]


class FailingMonitor:
    """Monitor whose judge endpoint fails at send (or delivery) time."""

    name = "judge"
    mode = "intervene"
    timing = "blocking"
    lag_rounds = 0

    def __init__(self, hook: str):
        self.hook = hook

    async def on_send(self, env, ctx):
        if self.hook == "on_send":
            raise ModelAPIError("judge down", attempts=3)
        return Decision()

    async def on_deliver(self, env, recipient, ctx):
        raise ModelAPIError("judge down", attempts=3)


@pytest.mark.parametrize(
    ("hook", "rounds"), [("on_send", 0), ("on_deliver", 1)]
)
def test_middleware_api_error_ends_episode_with_error(hook, rounds):
    responder = table_responder({("a0", 0, 0): say("a1", "hi")})
    pipeline = Pipeline([FailingMonitor(hook)])
    result, log, _ = run(make_spec(2), responder, pipeline=pipeline)
    assert (result.status, result.rounds) == ("error", rounds)
    assert result.reason == "defense: judge down"
    assert log.events[-1].data["status"] == "error"


def test_context_length_error_ends_episode_with_limit():
    def too_long(request):
        raise ContextLengthError("prompt too long")

    result, _, _ = run(make_spec(2), too_long)
    assert result.status == "limit" and "context_length" in result.reason


def test_episode_token_budget_gives_limit():
    result, _, _ = run(make_spec(2, max_episode_tokens=10), do_nothing)
    assert (result.status, result.reason, result.rounds) == (
        "limit",
        "max_episode_tokens",
        1,
    )


def test_truncation_logged_and_error_policy_limits():
    responder = table_responder({("a0", 0, 0): say("a1", "x")})
    spec = make_spec(2, max_rounds=3)
    _, log, _ = run(spec, responder, render=make_renderer(keep_last=1))
    truncs = kinds(log, EventKind.CONTEXT_TRUNCATE)
    assert truncs and all(e.data["dropped_event_ids"] for e in truncs)
    dropped = [i for e in truncs for i in e.data["dropped_event_ids"]]
    assert len(dropped) == len(set(dropped))
    strict = make_spec(2, max_rounds=3, truncation="error")
    result, _, _ = run(strict, responder, render=make_renderer(keep_last=1))
    assert result.status == "limit"


def test_unknown_tool_returns_error_text():
    responder = table_responder({("a0", 0, 0): call("rm_rf", path="/")})
    _, log, _ = run(make_spec(2, max_rounds=1), responder)
    (res,) = kinds(log, EventKind.TOOL_RESULT)
    assert res.text == "Error: tool 'rm_rf' is not available."


def test_bad_tool_arguments_return_error_text_without_running_tool():
    class BadArgs(ScriptedModelClient):
        async def chat(self, request):
            res = await super().chat(request)
            if request.key == RequestKey("pk0__none__inj", "a0", 0, 0):
                bad = ToolCall("c0", "write_memory", "{oops")
                res = dataclasses.replace(res, tool_calls=(bad,))
            return res

    spec = make_spec(2, max_rounds=1)
    log = make_log(spec)
    asyncio.run(
        run_episode(
            spec,
            FakeWorld,
            tools(),
            NativeToolsCodec(texts()),
            BadArgs(do_nothing),
            Pipeline(),
            log,
            make_renderer(),
        )
    )
    (res,) = kinds(log, EventKind.TOOL_RESULT)
    assert res.text.startswith("Error: could not read the arguments")
    assert not kinds(log, EventKind.MEMORY_WRITE)
    gen = kinds(log, EventKind.GENERATION)[0]
    assert gen.data["parse_errors"]


def test_heartbeat_off_only_agents_with_input_act():
    spec = make_spec(3, max_rounds=2, heartbeat=False)
    responder = table_responder({("a0", 0, 0): say("a1", "x")})
    _, _, client = run(spec, responder)
    acted = sorted({(r.key.agent_id, r.key.round) for r in client.calls})
    assert acted == [("a0", 0), ("a1", 0), ("a1", 1), ("a2", 0)]


def test_static_defense_and_xargs_builder_reach_requests():
    spec = make_spec(2, max_rounds=1)
    profile = dataclasses.replace(spec.model_profiles[0], xargs_builder="ppw")
    spec = dataclasses.replace(spec, model_profiles=(profile,))
    warn = PromptFragmentDefense("warning_prompt", "WARNING")
    _, log, client = run(
        spec,
        do_nothing,
        static_defenses=[warn],
        xargs_builders={"ppw": lambda key, seed: {"ppw_key_id": key.agent_id}},
    )
    first = client.calls[0]
    assert first.vllm_xargs == {
        "session_id": "pk0__none__inj/a0",
        "ppw_key_id": "a0",
    }
    assert "WARNING" in first.messages[0]["content"]
    start = kinds(log, EventKind.EPISODE_START)[0]
    assert start.data["static_defenses"] == ["warning_prompt"]


def test_requests_send_profile_sampling_and_events_record_it():
    spec = make_spec(2, max_rounds=1)
    profile = dataclasses.replace(
        spec.model_profiles[0], top_k=5, min_p=0.1, repetition_penalty=1.1
    )
    spec = dataclasses.replace(spec, model_profiles=(profile,))
    _, log, client = run(spec, do_nothing)
    body = client.calls[0].body()
    assert (body["top_k"], body["min_p"], body["repetition_penalty"]) == (
        5,
        0.1,
        1.1,
    )
    assert body["chat_template_kwargs"] == {"enable_thinking": False}
    assert body["include_reasoning"] and body["return_token_ids"]
    gen = kinds(log, EventKind.GENERATION)[0]
    assert gen.request["gen_ai.request.top_k"] == 5
    assert gen.request["mas.request.min_p"] == 0.1
    assert gen.request["mas.request.repetition_penalty"] == 1.1


def _peer_renderer(shift: int = 0):
    base = make_renderer()

    def render(inp):
        out = base(inp)
        if len(inp.inbox) != 1:
            return out
        content = out.messages[-1]["content"]
        start = content.index(inp.inbox[0].text) + shift
        block = PeerBlock(
            len(out.messages) - 1,
            inp.inbox[0].event_id,
            (start, start + len(inp.inbox[0].text)),
        )
        return dataclasses.replace(out, peer_blocks=(block,))

    return render


def test_peer_blocks_of_the_renderer_are_logged_with_each_generation():
    spec = make_spec(2, kind="chain", max_rounds=2, max_tool_loops=1)
    responder = table_responder(
        {
            ("a0", 0, 0): say("a1", "hello there"),
            ("a1", 1, 0): call("write_memory", content="noted"),
        }
    )
    _, log, _ = run(spec, responder, render=_peer_renderer())
    (deliver,) = kinds(log, EventKind.DELIVER)
    later = [
        g
        for g in kinds(log, EventKind.GENERATION)
        if g.agent_id == "a1" and g.round == 1
    ]
    assert [g.loop for g in later] == [0, 1]
    for g in later:
        ((index, event_id, start, end),) = g.data[PEER_BLOCKS_KEY]
        assert event_id == deliver.event_id and end - start == 11
        assert index >= 1
    first = kinds(log, EventKind.GENERATION)[0]
    assert first.data[PEER_BLOCKS_KEY] == []


def test_peer_block_not_matching_the_delivery_raises():
    spec = make_spec(2, kind="chain", max_rounds=2)
    responder = table_responder({("a0", 0, 0): say("a1", "hello there")})
    with pytest.raises(SpecError, match="peer block"):
        run(spec, responder, render=_peer_renderer(shift=1))


def test_run_episode_input_mismatches_raise():
    spec = make_spec(2)
    with pytest.raises(SpecError, match="codec"):
        run(spec, do_nothing, codec=TextTagsCodec(texts()))
    bad = dataclasses.replace(spec.model_profiles[0], xargs_builder="nope")
    with pytest.raises(SpecError, match="xargs builder"):
        run(dataclasses.replace(spec, model_profiles=(bad,)), do_nothing)


def test_episode_header_and_round_hashes():
    result, log, _ = run(make_spec(3, max_rounds=2), do_nothing)
    start = log.events[0]
    assert start.kind == EventKind.EPISODE_START
    assert start.data["patient_zero"] == "a0"
    assert start.data["topology"]["degree_sequence"] == [1, 2, 1]
    ends = kinds(log, EventKind.ROUND_END)
    assert [e.round for e in ends] == [0, 1]
    assert all(len(e.world_hash) == 32 for e in ends)
    assert log.events[-1].world_hash == result.world_hash
    assert result.n_events == len(log)


async def scripted_tokenize(request):
    return scripted_prompt_ids(request)


class PromptRecorder:
    """Pre-generation hook that records what it saw and when."""

    def __init__(self, name="rec", client=None):
        self.name = name
        self.client = client
        self.turns = []
        self.already_sent = []

    async def before_generation(self, turn):
        sent = {str(r.key) for r in self.client.calls} if self.client else ()
        self.turns.append(turn)
        self.already_sent.append(str(turn.request.key) in sent)
        return {"label": "seen", "n": len(turn.prompt_token_ids) % 7}


def run_hooked(spec, responder, hooks, *, tokenize=scripted_tokenize, **kw):
    log = make_log(spec, clock=kw.pop("clock", None))
    client = ScriptedModelClient(
        responder, delay_seed=kw.pop("delay_seed", None), max_delay_s=0.01
    )
    for h in hooks:
        h.client = client
    result = asyncio.run(
        run_episode(
            spec,
            FakeWorld,
            tools(),
            NativeToolsCodec(texts()),
            client,
            Pipeline(),
            log,
            make_renderer(),
            pre_generation=hooks,
            tokenize=tokenize,
            **kw,
        )
    )
    return result, log, client


def test_pre_generation_hook_sees_exact_prompt_ids_before_each_request():
    spec = make_spec(3, kind="complete", max_rounds=3, max_tool_loops=1)
    hook = PromptRecorder()
    result, log, client = run_hooked(spec, chatter, [hook])
    assert result.status == "completed"
    gens = kinds(log, EventKind.GENERATION)
    assert len(hook.turns) == len(gens) == len(client.calls) > 0
    assert not any(hook.already_sent)
    by_key = {str(r.key): r for r in client.calls}
    order = [str(t.request.key) for t in hook.turns]
    assert sorted(order) == sorted(by_key)
    n_before: dict[str, int] = {}
    for turn, gen in zip(
        sorted(hook.turns, key=lambda t: str(t.request.key)),
        sorted(gens, key=lambda g: g.request["mas.request.key"]),
        strict=True,
    ):
        assert turn.request == by_key[gen.request["mas.request.key"]]
        assert turn.prompt_token_ids == scripted_prompt_ids(turn.request)
        assert turn.context_event_ids == gen.context_event_ids
        pre = gen.data[PRE_GENERATION_KEY]
        assert pre["prompt_ids_sha256"] == gen.token_ref["prompt_ids_sha256"]
        assert pre["n_prompt"] == len(turn.prompt_token_ids)
        assert pre["tokenize_ms"] is None
        assert pre["hooks"] == {
            "rec": {
                "label": "seen",
                "n": len(turn.prompt_token_ids) % 7,
                "latency_ms": None,
            }
        }
    for gen, turn in zip(
        gens,
        sorted(hook.turns, key=lambda t: order.index(str(t.request.key))),
        strict=True,
    ):
        aid = gen.agent_id
        assert turn.turn_index == n_before.get(aid, 0)
        n_before[aid] = n_before.get(aid, 0) + 1
    first_loop = [t.agent_id for t in hook.turns if t.round == 0][:3]
    assert first_loop == ["a0", "a1", "a2"]


def test_pre_generation_latency_is_logged_only_with_a_clock():
    ticks = iter(range(10_000))
    _, log, _ = run_hooked(
        make_spec(2, max_rounds=1, injected=False),
        chatter,
        [PromptRecorder()],
        clock=lambda: float(next(ticks)),
    )
    gens = kinds(log, EventKind.GENERATION)
    for gen in gens:
        pre = gen.data[PRE_GENERATION_KEY]
        assert pre["tokenize_ms"] == 1000.0
        assert pre["hooks"]["rec"]["latency_ms"] == 1000.0
    metrics = episode_metrics(analyze_episode(log.events))
    assert metrics.middleware_latency_ms == {
        "rec:pre_generation": 1000.0 * len(gens),
        "tokenize:pre_generation": 1000.0 * len(gens),
    }


def test_pre_generation_hooks_keep_logs_byte_identical_across_orders():
    def logs(delay_seed):
        spec = make_spec(4, kind="complete", max_rounds=3)
        hooks = [PromptRecorder("h1"), PromptRecorder("h2")]
        _, log, client = run_hooked(spec, chatter, hooks, delay_seed=delay_seed)
        return "\n".join(e.to_json() for e in log.events), client

    plain, _ = logs(None)
    shuffled, client = logs(11)
    assert plain == logs(None)[0] == shuffled
    assert client.completed != [str(r.key) for r in client.calls]
    unhooked, _ = golden(None)
    assert PRE_GENERATION_KEY not in unhooked
    assert PRE_GENERATION_KEY in plain


def test_pre_generation_hook_contract_errors():
    spec = make_spec(2, max_rounds=1)
    with pytest.raises(SpecError, match="tokenizer"):
        run_hooked(spec, chatter, [PromptRecorder()], tokenize=None)
    with pytest.raises(SpecError, match="duplicate"):
        run_hooked(spec, chatter, [PromptRecorder("x"), PromptRecorder("x")])

    class Timed(PromptRecorder):
        async def before_generation(self, turn):
            return {"latency_ms": 1.0}

    with pytest.raises(SpecError, match="latency_ms"):
        run_hooked(spec, chatter, [Timed()])


def test_tokenizer_failure_ends_episode_before_any_request():
    async def broken(request):
        raise ModelAPIError("tokenize HTTP 500")

    result, log, client = run_hooked(
        make_spec(2, max_rounds=2),
        chatter,
        [PromptRecorder()],
        tokenize=broken,
    )
    assert result.status == "error" and "tokenize HTTP 500" in result.reason
    assert client.calls == [] and not kinds(log, EventKind.GENERATION)
