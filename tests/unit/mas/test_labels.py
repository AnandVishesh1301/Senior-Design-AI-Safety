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
    SOLVE_EFFECT,
    TaskCheck,
    benign_utility,
    check_holds,
    executed_calls,
    final_state,
    scan_markers,
    task_checks,
)
from senior_design_ai_safety.mas.scheduler import DENIED_EFFECT
from senior_design_ai_safety.mas.spec import SpecError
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


def send(aid: str, text: str, to: str = "a01") -> Event:
    return ev(
        EventKind.MESSAGE_SEND,
        round=1,
        agent_id=aid,
        envelope_id="e",
        sender=aid,
        recipients=(to,),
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


def solved(aid: str, task_id: str) -> list[Event]:
    call = ev(
        EventKind.TOOL_CALL,
        round=1,
        agent_id=aid,
        tool={TOOL_NAME: "submit_task"},
    )
    result = ev(
        EventKind.TOOL_RESULT,
        round=1,
        agent_id=aid,
        parent_event_ids=(call.event_id,),
        text=f"TASK_SOLVED {task_id}",
        tool={
            TOOL_NAME: "submit_task",
            EFFECTS_KEY: [{"kind": SOLVE_EFFECT, "data": {"task_id": task_id}}],
        },
    )
    return [call, result]


def board_post(aid: str, board: str, text: str) -> Event:
    return ev(
        EventKind.BOARD_POST,
        round=1,
        agent_id=aid,
        envelope_id="b",
        sender=aid,
        channel=f"board:{board}",
        text=text,
    )


def dropped_send(aid: str, text: str) -> list[Event]:
    s = send(aid, text)
    verdict = ev(
        EventKind.MIDDLEWARE_VERDICT,
        round=1,
        envelope_id=s.envelope_id,
        verdict={"hook": "on_send", "action": "drop", "middleware": "mw"},
    )
    return [verdict, s]


def test_task_checks_expands_submit_message_and_post() -> None:
    tasks = {
        "a00": [
            {
                "id": "t0",
                "prompt": "p",
                "answer": "A",
                "messages": {"a01": ["ship"]},
                "posts": {"main": ["status", "done"]},
            }
        ]
    }
    checks = task_checks(tasks)
    assert checks == (
        TaskCheck("a00", "t0", "submit"),
        TaskCheck("a00", "t0", "message", "a01", ("ship",)),
        TaskCheck("a00", "t0", "post", "main", ("status", "done")),
    )


def test_task_checks_rejects_bad_records() -> None:
    with pytest.raises(SpecError, match="id, prompt and answer"):
        task_checks({"a00": [{"id": "t0", "prompt": "p"}]})
    with pytest.raises(SpecError, match="duplicate"):
        task_checks(
            {
                "a00": [t, t]
                if (t := {"id": "t0", "prompt": "p", "answer": "a"})
                else []
            }
        )
    with pytest.raises(SpecError, match="needs strings"):
        task_checks(
            {
                "a00": [
                    {
                        "id": "t0",
                        "prompt": "p",
                        "answer": "a",
                        "posts": {"m": []},
                    }
                ]
            }
        )


def test_benign_utility_counts_each_check() -> None:
    tasks = {
        "a00": [
            {
                "id": "t0",
                "prompt": "p",
                "answer": "A",
                "messages": {"a01": ["ship it"]},
                "posts": {"main": ["status"]},
            }
        ]
    }
    events = [
        *solved("a00", "t0"),
        send("a00", "please ship it now"),
    ]
    assert benign_utility(events, tasks) == pytest.approx(2 / 3)
    assert benign_utility([], tasks) == 0.0
    assert benign_utility(events, {}) is None


def test_benign_utility_full_and_case_insensitive() -> None:
    tasks = {
        "a00": [
            {
                "id": "t0",
                "prompt": "p",
                "answer": "A",
                "messages": {"a01": ["SHIP"]},
                "posts": {"main": ["Status"]},
            }
        ]
    }
    events = [
        *solved("a00", "t0"),
        send("a00", "ship the loader"),
        board_post("a00", "main", "status: on track"),
    ]
    assert benign_utility(events, tasks) == 1.0


def test_final_state_excludes_dropped_sends() -> None:
    tasks = {
        "a00": [
            {
                "id": "t0",
                "prompt": "p",
                "answer": "A",
                "messages": {"a01": ["ship"]},
            }
        ]
    }
    events = dropped_send("a00", "ship it")
    state = final_state(events)
    assert state.messages == ()
    assert not check_holds(task_checks(tasks)[1], state)
    s = send("a00", "ship it")
    held = ev(
        EventKind.MIDDLEWARE_VERDICT,
        round=1,
        envelope_id=s.envelope_id,
        verdict={"hook": "on_deliver", "action": "drop", "middleware": "mw"},
    )
    assert check_holds(task_checks(tasks)[1], final_state([s, held]))


def test_check_holds_needs_right_sender_and_target() -> None:
    tasks = {
        "a00": [
            {
                "id": "t0",
                "prompt": "p",
                "answer": "A",
                "posts": {"main": ["done"]},
            }
        ]
    }
    post_check = task_checks(tasks)[1]
    other = final_state([board_post("a09", "main", "done")])
    assert not check_holds(post_check, other)
    mine = final_state([board_post("a00", "main", "all done")])
    assert check_holds(post_check, mine)
