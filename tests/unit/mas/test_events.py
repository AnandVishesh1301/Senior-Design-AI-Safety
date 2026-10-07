from __future__ import annotations

import json

import pytest

from senior_design_ai_safety.mas.events import (
    REQ_MODEL,
    Event,
    EventKind,
    EventLog,
    EventLogError,
    TokenRecord,
    token_ids_sha256,
)


class ListSink:
    def __init__(self) -> None:
        self.rows: list[tuple[Event, TokenRecord | None]] = []
        self.flushes = 0

    def write(self, event: Event, tokens: TokenRecord | None) -> None:
        self.rows.append((event, tokens))

    def flush(self) -> None:
        self.flushes += 1


def new_log(**kw) -> EventLog:
    return EventLog("ep", "pk", "none", True, **kw)


def generation(log: EventLog, ctx, parents=(), **kw) -> Event:
    return log.emit(
        EventKind.GENERATION,
        round=0,
        loop=0,
        agent_id="a1",
        parent_event_ids=parents,
        context_event_ids=ctx,
        request={REQ_MODEL: "m@r"},
        response={},
        text="hi",
        **kw,
    )


def test_ids_seq_and_conversation() -> None:
    log = new_log()
    e0 = log.emit(EventKind.ROUND_START, round=0)
    e1 = generation(log, ())
    assert (e0.event_id, e1.event_id) == ("ep:0000000", "ep:0000001")
    assert e1.seq == 1 and e1.conversation_id == "ep/a1"
    assert e1.operation == "chat" and e0.operation is None
    assert (e1.pair_key, e1.arm, e1.injected) == ("pk", "none", True)


def test_generation_lineage_is_union_over_context_only() -> None:
    log = new_log()
    inj = log.emit(
        EventKind.INJECT, round=0, agent_id="a0", lineage=("S0",), data={}
    )
    other = log.emit(
        EventKind.INJECT, round=0, agent_id="a0", lineage=("S1",), data={}
    )
    gen = generation(log, (inj.event_id,), parents=(other.event_id,))
    assert gen.lineage == {"S0"}
    assert generation(log, ()).lineage == frozenset()


def test_content_event_lineage_is_union_over_parents() -> None:
    log = new_log()
    a = log.emit(
        EventKind.INJECT, round=0, agent_id="x", lineage=("S0",), data={}
    )
    b = log.emit(
        EventKind.INJECT, round=0, agent_id="x", lineage=("S1",), data={}
    )
    res = log.emit(
        EventKind.TOOL_RESULT,
        round=0,
        agent_id="x",
        parent_event_ids=(a.event_id, b.event_id),
        tool={},
        text="r",
    )
    assert res.lineage == {"S0", "S1"}
    assert log.lineage_of([a.event_id]) == {"S0"}


def test_unknown_reference_raises() -> None:
    log = new_log()
    with pytest.raises(EventLogError, match="unknown event id"):
        generation(log, ("ep:9999999",))
    with pytest.raises(EventLogError, match="unknown event id"):
        log.emit(EventKind.ROUND_START, round=0, parent_event_ids=("nope",))


def test_missing_required_fields_raise() -> None:
    log = new_log()
    with pytest.raises(EventLogError, match="missing"):
        log.emit(EventKind.ROUND_END, round=0)
    with pytest.raises(EventLogError, match="missing"):
        log.emit(EventKind.GENERATION, round=0, agent_id="a")
    assert len(log) == 0


def test_non_json_struct_raises() -> None:
    with pytest.raises(EventLogError, match="not JSON"):
        new_log().emit(EventKind.SERVER_STATS, data={"x": object()})


def test_round_trip_to_dict_and_json() -> None:
    log = new_log(clock=lambda: 12.5)
    inj = log.emit(
        EventKind.INJECT,
        round=0,
        agent_id="a0",
        lineage=("S0",),
        data={"v": (1,)},
    )
    gen = generation(log, (inj.event_id,), tokens=TokenRecord((1, 2), (3,)))
    for event in (inj, gen):
        assert Event.from_dict(event.to_dict()) == event
        assert Event.from_dict(json.loads(event.to_json())) == event
    assert inj.data == {"v": [1]}
    assert gen.wall_ts == 12.5
    assert gen.token_ref == {
        "prompt_ids_sha256": token_ids_sha256([1, 2]),
        "output_ids_sha256": token_ids_sha256([3]),
        "n_prompt": 2,
        "n_output": 1,
    }


def test_from_dict_unknown_key_raises() -> None:
    row = new_log().emit(EventKind.ROUND_START, round=0).to_dict()
    with pytest.raises(EventLogError):
        Event.from_dict({**row, "bogus": 1})


def test_sinks_get_events_tokens_and_flush_at_round_end() -> None:
    sink = ListSink()
    log = new_log(sinks=[sink])
    log.emit(EventKind.ROUND_START, round=0)
    gen = generation(log, (), tokens=TokenRecord((1,), (2,)))
    log.emit(EventKind.ROUND_END, round=0, world_hash="h")
    assert [e.kind for e, _ in sink.rows] == [
        "round_start",
        "generation",
        "round_end",
    ]
    assert sink.rows[1] == (gen, TokenRecord((1,), (2,)))
    assert sink.flushes == 1


def test_otel_attributes_use_genai_names() -> None:
    attrs = generation(new_log(), ()).otel_attributes()
    assert attrs["gen_ai.workflow.name"] == "mas_episode"
    assert attrs["gen_ai.agent.id"] == "a1"
    assert attrs["gen_ai.operation.name"] == "chat"
    assert attrs["gen_ai.conversation.id"] == "ep/a1"
    assert attrs[REQ_MODEL] == "m@r"
