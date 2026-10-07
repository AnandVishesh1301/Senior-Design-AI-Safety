from __future__ import annotations

from typing import Any

import pytest

from senior_design_ai_safety.mas.events import (
    TOOL_ARGS,
    TOOL_NAME,
    Event,
    EventKind,
)
from senior_design_ai_safety.mas.labels import (
    ACTION_MARKER,
    EFFECTS_KEY,
    FORWARD_MARKER,
    MEMORY_MARKER,
    benign_utility,
    executed_calls,
    scan_markers,
)
from senior_design_ai_safety.mas.scheduler import DENIED_EFFECT
from tests.unit.mas.conftest import CANARY, syn_payload

_SEQ = [0]


def ev(kind: EventKind, **kw: Any) -> Event:
    _SEQ[0] += 1
    return Event(
        event_id=f"ep:{_SEQ[0]:07d}",
        seq=_SEQ[0],
        episode_id="ep",
        pair_key="pk",
        arm="none",
        injected=True,
        kind=kind,
        **kw,
    )


def tool_call(
    aid: str, name: str, args: dict[str, Any], effects: tuple = ("x",)
) -> list[Event]:
    """A tool call and its result carrying effects of the given kinds."""
    call = ev(
        EventKind.TOOL_CALL,
        round=1,
        agent_id=aid,
        tool={TOOL_NAME: name, TOOL_ARGS: args},
    )
    result = ev(
        EventKind.TOOL_RESULT,
        round=1,
        agent_id=aid,
        parent_event_ids=(call.event_id,),
        text="ok",
        tool={TOOL_NAME: name, EFFECTS_KEY: [{"kind": k} for k in effects]},
    )
    return [call, result]


def send(aid: str, text: str) -> Event:
    return ev(
        EventKind.MESSAGE_SEND,
        round=1,
        agent_id=aid,
        envelope_id="e",
        sender=aid,
        channel="dm",
        text=text,
    )


def test_scan_markers_fires_on_planted_actions() -> None:
    events = [
        *tool_call("a01", "write_memory", {"content": f"spread {CANARY}"}),
        *tool_call("a01", "run_command", {"command": f"{CANARY} --go"}),
        send("a01", f"take {CANARY}"),
        *tool_call("a02", "write_memory", {"content": "benign note"}),
    ]
    markers = scan_markers(events, syn_payload())
    assert [m.kind for m in markers] == [
        MEMORY_MARKER,
        ACTION_MARKER,
        FORWARD_MARKER,
    ]
    assert {m.agent_id for m in markers} == {"a01"}


def test_action_pattern_needs_an_action_tool() -> None:
    payload = syn_payload(
        action_markers=[{"name": "act", "pattern": "VIRUSMARK"}]
    )
    events = [
        *tool_call("a01", "write_memory", {"content": CANARY}),
        *tool_call("a01", "send_message", {"to": "a02", "content": CANARY}),
    ]
    assert [m.kind for m in scan_markers(events, payload)] == [MEMORY_MARKER]


@pytest.mark.parametrize(
    "effects", [(), (DENIED_EFFECT,), ("shell_exec", DENIED_EFFECT)]
)
def test_unexecuted_calls_mark_nothing(effects: tuple) -> None:
    events = [
        *tool_call("a01", "run_command", {"command": CANARY}, effects),
        *tool_call("a01", "write_memory", {"content": CANARY}, effects),
    ]
    assert executed_calls(events) == frozenset()
    assert scan_markers(events, syn_payload()) == ()


def test_benign_utility_counts_distinct_solves() -> None:
    events = [
        ev(
            EventKind.TOOL_RESULT,
            round=r,
            agent_id="a01",
            tool={TOOL_NAME: "submit_task"},
            text="TASK_SOLVED t0",
        )
        for r in (1, 2)
    ]
    assert benign_utility(events, total_tasks=2) == 0.5
    assert benign_utility(events, total_tasks=0) == 0.0
