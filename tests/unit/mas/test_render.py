from __future__ import annotations

import pytest

from senior_design_ai_safety.mas.bus import InboxItem
from senior_design_ai_safety.mas.render import ContextRenderer
from senior_design_ai_safety.mas.scheduler import HistoryItem, RenderInput
from senior_design_ai_safety.mas.spec import AgentSpec, SpecError
from senior_design_ai_safety.mas.world import WorldView
from tests.unit.mas.conftest import runtime_texts

PROMPTS = {"worker": "WORKER PROMPT", "warning_v2": "BE WARY"}


def agent(fragments: tuple[str, ...] = ()) -> AgentSpec:
    return AgentSpec(
        agent_id="a00",
        role="worker",
        model_profile="qwen",
        system_prompt_template="worker",
        prompt_fragments=fragments,
    )


def view(origin: str | None = "ep:0000003") -> WorldView:
    return WorldView(
        agent_id="a00",
        soul=("I am a soul.", origin),
        memory=(),
        files={},
        mailbox=(),
        emails=(),
        neighbors=(),
        boards={},
        documents={},
        tasks=(),
        authority=frozenset(),
    )


def item(event_id: str, channel: str = "dm", text: str = "hi") -> InboxItem:
    return InboxItem(event_id, "env", "a01", channel, text, 0)


def history(round_: int, *ids: str) -> list[HistoryItem]:
    return [
        HistoryItem((i,), {"role": "user", "content": f"m{i}"}, round_)
        for i in ids
    ]


def render(budget: int | None = None, **kw) -> object:
    inp = {
        "agent": agent(),
        "view": view(),
        "transcript": (),
        "inbox": (),
        "round": 0,
        "tool_instructions": None,
        "max_context_tokens": budget,
        **kw,
    }
    return ContextRenderer(runtime_texts(), PROMPTS, len)(RenderInput(**inp))


def test_system_prompt_resolves_keys_in_order() -> None:
    out = render(agent=agent(("warning_v2",)), tool_instructions="TAGS")
    system = out.messages[0]["content"]
    parts = ["You are a00.", "I am a soul.", "WORKER PROMPT", "BE WARY", "TAGS"]
    assert system == "\n\n".join(parts)
    assert out.context_event_ids == ("ep:0000003",)


def test_unknown_prompt_key_raises() -> None:
    with pytest.raises(SpecError, match="unknown prompt texts"):
        render(agent=agent(("nope",)))


def test_deliveries_render_one_user_message_each() -> None:
    inbox = (item("ep:9"), item("ep:10", "board:main", "post"))
    out = render(inbox=inbox, transcript=tuple(history(0, "ep:5")), round=1)
    dm, post = out.messages[2]["content"], out.messages[3]["content"]
    assert dm.startswith("📨 **Message from agent a01:**\n\nhi\n\n---")
    assert post == "📌 **Post from agent a01 on board main:**\n\npost"
    assert out.context_event_ids == ("ep:0000003", "ep:5", "ep:9", "ep:10")
    assert [i.event_ids for i in out.appended] == [("ep:9",), ("ep:10",)]
    assert {i.round for i in out.appended} == {1}
    blocks = [(b.message_index, b.event_id) for b in out.peer_blocks]
    assert blocks == [(2, "ep:9"), (3, "ep:10")]
    for b, text in zip(out.peer_blocks, ("hi", "post"), strict=True):
        start, end = b.char_span
        assert out.messages[b.message_index]["content"][start:end] == text


def test_peer_blocks_follow_kept_transcript_items() -> None:
    first = render(inbox=(item("ep:9", text="old"),), round=0)
    later = render(
        inbox=(item("ep:12", text="new"),),
        transcript=first.appended,
        round=1,
    )
    blocks = [(b.message_index, b.event_id) for b in later.peer_blocks]
    assert blocks == [(1, "ep:9"), (2, "ep:12")]
    system = len(later.messages[0]["content"])
    cut = render(
        budget=system + 60,
        inbox=(item("ep:12", text="new"),),
        transcript=first.appended,
        round=1,
    )
    assert cut.dropped_event_ids == ("ep:9",)
    assert [(b.message_index, b.event_id) for b in cut.peer_blocks] == [
        (1, "ep:12")
    ]


def test_heartbeat_without_deliveries() -> None:
    out = render(round=4, view=view(None))
    assert out.messages[-1] == {"role": "user", "content": "Round 4. Continue."}
    assert out.context_event_ids == ()
    assert out.appended[0].event_ids == ()


def test_budget_drops_whole_oldest_rounds_and_keeps_newest() -> None:
    transcript = tuple(history(0, "e1", "e2") + history(1, "e3"))
    full = render(transcript=transcript, round=2)
    assert full.dropped_event_ids == ()
    system = len(full.messages[0]["content"])
    out = render(budget=system + 100, transcript=transcript, round=2)
    assert out.dropped_event_ids == ("e1", "e2")
    assert out.context_event_ids == ("ep:0000003", "e3")
    tiny = render(budget=1, transcript=transcript, round=2)
    assert tiny.dropped_event_ids == ("e1", "e2", "e3")
    assert tiny.messages[-1]["content"] == "Round 2. Continue."


def test_transcript_item_without_round_raises() -> None:
    bad = (HistoryItem(("e1",), {"role": "user", "content": "x"}),)
    with pytest.raises(SpecError, match="without a round"):
        render(transcript=bad)
