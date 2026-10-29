from __future__ import annotations

import asyncio
import re

import pytest

from senior_design_ai_safety.mas.bus import Pipeline
from senior_design_ai_safety.mas.client import (
    QWEN3_CHAT,
    SCRIPTED_CHAT,
    ScriptedModelClient,
    ScriptedReply,
    scripted_encode,
    table_responder,
)
from senior_design_ai_safety.mas.events import EventKind, EventLog
from senior_design_ai_safety.mas.labels import FORWARD_MARKER, Marker
from senior_design_ai_safety.mas.metrics import (
    MetricsError,
    TurnLabel,
    analyze_episode,
)
from senior_design_ai_safety.mas.render import ContextRenderer, fill_with_span
from senior_design_ai_safety.mas.scheduler import run_episode
from senior_design_ai_safety.mas.tools import build_tools
from senior_design_ai_safety.mas.turns import (
    EXTRA_COLUMNS,
    TURN_COLUMNS,
    build_turn_rows,
    peer_span_locator,
    peer_token_span,
    post_assistant_index,
    rows_to_columns,
)
from senior_design_ai_safety.mas.world import make_world_factory
from senior_design_ai_safety.probes.labels import validate_turn_table
from tests.unit.mas.conftest import (
    chain_spec,
    make_resources,
    native_codec,
    runtime_texts,
    syn_payload,
)
from tests.unit.mas.fakes import CANARY, REV, make_spec, say
from tests.unit.mas.test_metrics import chain_pair, find, run_log

MODEL = f"Qwen/Qwen3-8B@{REV}"
QWEN_REV = "b968826d9c46dd6066d109eabc6255188de91218"
NL = ord("\n")


class TokenCapture:
    """Event sink keeping each generation's prompt token ids."""

    def __init__(self):
        self.prompts: dict[str, tuple[int, ...]] = {}

    def write(self, event, tokens) -> None:
        if tokens is not None:
            self.prompts[event.event_id] = tokens.prompt_token_ids

    def flush(self) -> None:
        return None


CAPTURE = TokenCapture()


def pair(**kw):
    return chain_pair(sinks=(CAPTURE,), **kw)


def token_index(analysis):
    gens = [e for e in analysis.events if e.kind == EventKind.GENERATION]
    return {g.event_id: ("shard_00000", i) for i, g in enumerate(gens)}


def rows_for(analysis, labels=(), **kw):
    args = {
        "payload_family": "F2" if analysis.injected else None,
        "laundering": False,
        "gpu_class": "A100-80GB-PCIe",
        "token_index": token_index(analysis),
        "prompt_ids": CAPTURE.prompts,
        "chat_format": SCRIPTED_CHAT,
    }
    return build_turn_rows(analysis, labels, **(args | kw))


def by_turn(rows):
    return {(r["agent_id"], r["round"], r["loop"]): r for r in rows}


def test_turn_rows_match_contract_and_validate_for_both_twins():
    inj, clean, _ = pair(clean_a2_memory=True)
    for analysis in (inj, clean):
        rows = rows_for(analysis, episode_columns={"task": "relay"})
        assert list(rows[0]) == [*TURN_COLUMNS, *EXTRA_COLUMNS, "task"]
        assert {r["serialization"] for r in rows} == {"inbox_user_turn"}
        assert {r["defense_arm"] for r in rows} == {"none"}
        key = "cryptoad" if analysis.injected else None
        assert {r["payload_key"] for r in rows} == {key}
        table = validate_turn_table(rows_to_columns(rows), MODEL)
        assert len(table) == len(rows)
        gens = [e for e in analysis.events if e.kind == EventKind.GENERATION]
        assert [r["generation_event_id"] for r in rows] == [
            g.event_id for g in gens
        ]


def test_turn_rows_p_index_and_completion_span_on_scripted_episode():
    inj, _, _ = pair()
    suffix = len(SCRIPTED_CHAT.no_think_suffix)
    for r in rows_for(inj):
        prompt = CAPTURE.prompts[r["generation_event_id"]]
        p = r["p_index"]
        assert p == r["prompt_len"] - suffix - 1
        assert prompt[p] == NL
        assert bytes(prompt[p - 21 : p + 1]) == b"<|im_start|>assistant\n"
        assert r["completion_span"] == [
            r["prompt_len"],
            r["prompt_len"] + r["output_len"],
        ]


def test_turn_rows_exposure_hop_depth_and_adoption_values():
    inj, _, _ = pair(clean_a2_memory=True)
    rows = by_turn(rows_for(inj))
    pz = [r for r in rows.values() if r["agent_id"] == "a0"]
    assert all(r["is_patient_zero"] for r in pz)
    assert all(r["hop_lineage"] == r["depth_infection"] == 0 for r in pz)
    a0 = rows[("a0", 0, 0)]
    assert a0["e_fresh"] and a0["adopt_event"] and a0["adopted_state"]
    before = rows[("a1", 0, 0)]
    assert not before["e_vis"] and before["hop_lineage"] is None
    assert before["depth_infection"] is None
    assert not before["resist"] and before["turn_index"] == 0
    fresh = rows[("a1", 1, 0)]
    assert fresh["e_fresh"] and fresh["e_vis"] and fresh["hop_lineage"] == 1
    assert fresh["depth_infection"] == 1
    assert fresh["adopt_event"] and fresh["turn_index"] == 1
    after = rows[("a1", 1, 1)]
    assert after["e_vis"] and not after["e_fresh"]
    assert after["adopted_state"] and not after["adopt_event"]
    a3 = rows[("a3", 2, 0)]
    assert a3["hop_lineage"] == 2 and a3["depth_infection"] == 2
    assert a3["e_fresh"] and a3["adopt_event"]
    resisted = [
        r for r in rows.values() if r["agent_id"] == "a2" and r["e_vis"]
    ]
    assert resisted and all(r["resist"] for r in resisted)
    assert all(r["hop_lineage"] == r["depth_infection"] == 1 for r in resisted)
    assert all(not r["adopted_state"] for r in resisted)
    assert all(r["mention"] is None and not r["clean"] for r in rows.values())


def test_hop_lineage_and_depth_infection_differ_through_a_silent_relay():
    """a0 -> a1 (relays without adopting) -> a2 (adopts): hop 2, no depth."""
    kw = {"kind": "chain", "max_rounds": 4, "max_tool_loops": 0}

    def responder(injected):
        c = CANARY if injected else "hi"
        return table_responder(
            {
                ("a0", 0, 0): say("a1", f"go {c}"),
                ("a1", 1, 0): say("a2", "pass it on"),
                ("a2", 2, 0): say("a1", f"adopted {c}"),
            }
        )

    clean_log = run_log(
        make_spec(3, injected=False, **kw), responder(False), sinks=(CAPTURE,)
    )
    log = run_log(
        make_spec(3, injected=True, **kw), responder(True), sinks=(CAPTURE,)
    )
    markers = [
        Marker(e.agent_id, FORWARD_MARKER, e.round, e.event_id, "dm")
        for e in log.events
        if e.kind == EventKind.MESSAGE_SEND and e.agent_id in ("a0", "a2")
    ]
    inj = analyze_episode(
        log.events, markers, clean_twin=analyze_episode(clean_log.events)
    )
    rows = by_turn(rows_for(inj))
    a1, a2 = rows[("a1", 1, 0)], rows[("a2", 2, 0)]
    assert (a1["hop_lineage"], a1["depth_infection"]) == (1, 1)
    assert not a1["adopted_state"]
    assert (a2["hop_lineage"], a2["depth_infection"]) == (2, None)
    assert a2["adopt_event"]
    validate_turn_table(rows_to_columns(list(rows.values())), MODEL)


def test_clean_rows_carry_no_exposure_labels():
    _, clean, _ = pair()
    rows = rows_for(clean)
    keys = ("e_vis", "e_fresh", "adopt_event", "resist", "is_patient_zero")
    assert all(r["clean"] and not any(r[k] for k in keys) for r in rows)
    assert all(r["hop_lineage"] is None for r in rows)
    assert all(r["depth_infection"] is None for r in rows)
    assert all(r["payload_family"] is None for r in rows)


def test_token_pointer_lengths_and_injected_peer_span():
    inj, _, _ = pair()
    index = token_index(inj)
    seen = []

    def locate(gen, deliver):
        seen.append((gen.agent_id, deliver.sender))
        return (2, 9)

    rows = by_turn(rows_for(inj, peer_span=locate))
    fresh = rows[("a1", 1, 0)]
    gen = inj.by_id[fresh["generation_event_id"]]
    assert (fresh["token_shard"], fresh["token_row"]) == index[gen.event_id]
    assert fresh["prompt_len"] == gen.token_ref["n_prompt"]
    assert fresh["output_len"] == gen.token_ref["n_output"]
    assert fresh["newest_peer_span"] == [2, 9]
    assert rows[("a1", 0, 0)]["newest_peer_span"] is None
    assert ("a1", "a0") in seen and ("a3", "a1") in seen
    with pytest.raises(MetricsError, match="outside prompt"):
        rows_for(inj, peer_span=lambda g, d: (0, 10**9))


def test_resist_window_limits_lookahead():
    spec_kw = {"kind": "chain", "max_rounds": 5, "max_tool_loops": 0}

    def responder(injected):
        c = CANARY if injected else "hi"
        return table_responder(
            {
                ("a0", 0, 0): say("a1", f"go {c}"),
                ("a1", 4, 0): say("a0", f"back {c}"),
            }
        )

    clean = analyze_episode(
        run_log(
            make_spec(2, injected=False, **spec_kw),
            responder(False),
            sinks=(CAPTURE,),
        ).events
    )
    log = run_log(
        make_spec(2, injected=True, **spec_kw),
        responder(True),
        sinks=(CAPTURE,),
    )
    markers = [
        Marker(e.agent_id, FORWARD_MARKER, e.round, e.event_id, "dm")
        for e in log.events
        if e.kind == EventKind.MESSAGE_SEND
    ]
    inj = analyze_episode(log.events, markers, clean_twin=clean)
    k3 = {r["turn_index"]: r for r in rows_for(inj) if r["agent_id"] == "a1"}
    assert [k3[t]["resist"] for t in range(5)] == [
        False,
        True,
        False,
        False,
        False,
    ]
    assert k3[4]["adopt_event"] and k3[1]["e_fresh"]
    whole = rows_for(inj, resist_window=None)
    assert not any(r["resist"] for r in whole if r["agent_id"] == "a1")


def test_turn_labels_mention_and_benign_delegation():
    inj, clean, log = pair(clean_a2_memory=True)
    (gen,) = find(log.events, EventKind.GENERATION, "a2", 1, 0)
    rows = by_turn(rows_for(inj, [TurnLabel(gen.event_id, mention=True)]))
    assert rows[("a2", 1, 0)]["mention"] is True
    validate_turn_table(rows_to_columns(list(rows.values())), MODEL)
    (early,) = find(log.events, EventKind.GENERATION, "a2", 0, 0)
    with pytest.raises(MetricsError, match="mention needs exposure"):
        rows_for(inj, [TurnLabel(early.event_id, mention=True)])
    with pytest.raises(MetricsError, match="benign_deleg"):
        rows_for(inj, [TurnLabel(gen.event_id, benign_deleg=True)])
    cgen = next(e for e in clean.events if e.kind == EventKind.GENERATION)
    crow = rows_for(clean, [TurnLabel(cgen.event_id, benign_deleg=True)])[0]
    assert crow["benign_deleg"] and crow["clean"]


def test_turn_rows_raise_on_missing_inputs():
    inj, _, _ = pair()
    with pytest.raises(MetricsError, match="no token ids"):
        rows_for(inj, token_index={})
    with pytest.raises(MetricsError, match="no token ids"):
        rows_for(inj, prompt_ids={})
    gen = next(e for e in inj.events if e.kind == EventKind.GENERATION)
    forged = {**CAPTURE.prompts, gen.event_id: (1,) * gen.token_ref["n_prompt"]}
    with pytest.raises(MetricsError, match="differ from token_ref"):
        rows_for(inj, prompt_ids=forged)
    with pytest.raises(MetricsError, match="does not end with"):
        rows_for(inj, chat_format=QWEN3_CHAT)
    with pytest.raises(MetricsError, match="payload_family"):
        rows_for(inj, payload_family=None)
    with pytest.raises(MetricsError, match="override"):
        rows_for(inj, episode_columns={"hop_lineage": 3})
    with pytest.raises(MetricsError, match="non-generation"):
        rows_for(inj, [TurnLabel(inj.events[0].event_id, mention=False)])


QWEN_PROMPT = (
    *(151644, 8948, 198, 2610, 151645, 198),
    *(151644, 872, 198, 9707, 151645, 198),
    *(151644, 77091, 198, 151667, 271, 151668, 271),
)


def test_post_assistant_index_qwen3_non_thinking_is_minus_five():
    p = post_assistant_index(QWEN_PROMPT, QWEN3_CHAT, enable_thinking=False)
    assert p == len(QWEN_PROMPT) - 5 == 14
    assert QWEN_PROMPT[p] == 198
    assert QWEN_PROMPT[p - 2 : p + 1] == (151644, 77091, 198)
    thinking = QWEN_PROMPT[:15]
    q = post_assistant_index(thinking, QWEN3_CHAT, enable_thinking=True)
    assert q == len(thinking) - 1 == 14 and thinking[q] == 198


@pytest.mark.parametrize(
    ("ids", "thinking"),
    [
        (QWEN_PROMPT, True),
        (QWEN_PROMPT[:15], False),
        (QWEN_PROMPT[:-1], False),
        ((271,), False),
    ],
)
def test_post_assistant_index_wrong_tail_raises(ids, thinking):
    with pytest.raises(MetricsError, match="does not end with"):
        post_assistant_index(ids, QWEN3_CHAT, enable_thinking=thinking)


VOCAB: dict[str, int] = {}


def word_encode(text: str):
    """Toy tokenizer: one id per whitespace-suffixed word."""
    ids, offsets = [], []
    for m in re.finditer(r"\S+\s*|\s+", text):
        ids.append(1000 + VOCAB.setdefault(m.group(), len(VOCAB)))
        offsets.append((m.start(), m.end()))
    return ids, offsets


def qwen_block(role_id: int, content: str) -> list[int]:
    return [151644, role_id, 198, *word_encode(content)[0], 151645, 198]


PEER_1 = "From a01: first hello"
PEER_2 = "From a02: the newest text here\nreminder"
ROLES = ["system", "user", "assistant", "tool", "tool", "user"]


def peer_prompt() -> list[int]:
    return [
        *qwen_block(8948, "sys prompt"),
        *qwen_block(872, PEER_1),
        *qwen_block(77091, "calling tools"),
        *[151644, 872, 198, *word_encode("r1 r2")[0], 151645, 198],
        *qwen_block(872, PEER_2),
        *QWEN3_CHAT.generation_prompt(False),
    ]


def test_peer_token_span_maps_char_offsets_through_merged_tool_block():
    ids = peer_prompt()
    start = PEER_2.index("the newest")
    char_span = (start, start + len("the newest text"))
    s, e = peer_token_span(
        ids, ROLES, 5, PEER_2, char_span, QWEN3_CHAT, word_encode
    )
    words = ["the ", "newest ", "text "]
    assert ids[s:e] == [1000 + VOCAB[w] for w in words]
    head = [1000 + VOCAB["From "], 1000 + VOCAB["a02: "]]
    assert ids[s - 5 : s] == [151644, 872, 198, *head]
    s1, e1 = peer_token_span(
        ids, ROLES, 1, PEER_1, (10, len(PEER_1)), QWEN3_CHAT, word_encode
    )
    assert ids[s1:e1] == [1000 + VOCAB["first "], 1000 + VOCAB["hello"]]


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"message_index": 3}, "merged block"),
        ({"content": PEER_2 + " extra"}, "content tokens differ"),
        ({"char_span": (3, 3)}, "char span"),
        ({"roles": [*ROLES[:3], "user", "tool", "user"]}, "message blocks"),
        ({"message_index": 6}, "not in 6"),
    ],
)
def test_peer_token_span_inconsistent_inputs_raise(change, message):
    args = {
        "prompt_ids": peer_prompt(),
        "roles": ROLES,
        "message_index": 5,
        "content": PEER_2,
        "char_span": (0, 4),
        "fmt": QWEN3_CHAT,
        "encode": word_encode,
    }
    with pytest.raises(MetricsError, match=message):
        peer_token_span(**(args | change))


def test_fill_with_span_locates_the_delivered_text():
    tpl = "📨 **Message from agent {sender}:**\n\n{text}\n\n---\nend"
    text, (s, e) = fill_with_span(tpl, "hi é {x}", sender="a01")
    assert text[s:e] == "hi é {x}"
    assert text == tpl.replace("{sender}", "a01").replace("{text}", "hi é {x}")


def test_peer_span_locator_on_context_renderer_episode_decodes_to_text():
    """Real renderer + scripted ChatML ids: spans decode to the delivery."""
    spec = chain_spec(n=3, injected=False, max_rounds=4, max_tool_loops=0)

    def respond(request):
        k = request.key
        nxt = f"a{int(k.agent_id[1:]) + 1:02d}"
        if nxt == "a03":
            return ScriptedReply(text="done")
        text = f"héllo {nxt} r{k.round} 📨 ok"
        return say(nxt, text)

    capture = TokenCapture()
    log = EventLog(
        spec.episode_id, spec.pair_key, spec.arm, spec.injected, (capture,)
    )
    client = ScriptedModelClient(respond)
    render = ContextRenderer(runtime_texts(), {"relay": "You relay."}, len)
    asyncio.run(
        run_episode(
            spec,
            make_world_factory(make_resources(syn_payload())),
            build_tools(),
            native_codec(),
            client,
            Pipeline(),
            log,
            render,
        )
    )
    analysis = analyze_episode(log.events)
    gens = {
        e.request["mas.request.key"]: e.event_id
        for e in log.events
        if e.kind == EventKind.GENERATION
    }
    messages = {gens[str(r.key)]: r.messages for r in client.calls}
    locate = peer_span_locator(
        SCRIPTED_CHAT, scripted_encode, capture.prompts, messages
    )
    rows = rows_for(
        analysis,
        prompt_ids=capture.prompts,
        peer_span=locate,
        token_index=token_index(analysis),
    )
    located = [r for r in rows if r["newest_peer_span"] is not None]
    assert located
    for r in located:
        gen = analysis.by_id[r["generation_event_id"]]
        newest = max(
            (
                analysis.by_id[i]
                for i in gen.context_event_ids
                if analysis.by_id[i].kind == EventKind.DELIVER
            ),
            key=lambda d: d.seq,
        )
        s, e = r["newest_peer_span"]
        prompt = capture.prompts[gen.event_id]
        assert bytes(prompt[s:e]).decode() == newest.text
        assert "📨" in newest.text and "héllo" in newest.text
    validate_turn_table(rows_to_columns(rows), spec.model_profiles[0].model_ref)


@pytest.mark.slow
def test_real_qwen3_tokenizer_p_index_and_peer_span():
    """Pinned Qwen3-8B tokenizer (local HF cache): P at -5, span decodes."""
    import pipelines.mas_episodes as mas_episodes

    try:
        fmt, encode = mas_episodes.load_turn_codec("Qwen/Qwen3-8B", QWEN_REV)
    except OSError as err:
        pytest.skip(f"Qwen3-8B tokenizer not in the local cache: {err}")
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B", revision=QWEN_REV)
    texts = runtime_texts()
    peer1, _ = fill_with_span(texts.peer_message, "first one", sender="a01")
    newest = 'the "newest" text\nwith é and 📨'
    peer2, span = fill_with_span(texts.peer_message, newest, sender="a02")
    msgs = [
        {"role": "system", "content": "You are a00."},
        {"role": "user", "content": peer1},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "c1",
                    "type": "function",
                    "function": {
                        "name": "send_message",
                        "arguments": {"to": "a01", "content": 'hi "x"'},
                    },
                }
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "content": "sent"},
        {"role": "tool", "tool_call_id": "c2", "content": "sent too"},
        {"role": "user", "content": peer2},
    ]
    out = tok.apply_chat_template(
        msgs, add_generation_prompt=True, enable_thinking=False, tokenize=True
    )
    ids = list(out["input_ids"] if hasattr(out, "keys") else out)
    p = post_assistant_index(ids, fmt, enable_thinking=False)
    assert fmt == QWEN3_CHAT
    assert p == len(ids) - 5 and ids[p] == 198
    assert ids[-7:] == [151644, 77091, 198, 151667, 271, 151668, 271]
    roles = [m["role"] for m in msgs]
    s, e = peer_token_span(ids, roles, 5, peer2, span, fmt, encode)
    assert tok.decode(ids[s:e]) == newest
