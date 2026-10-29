from __future__ import annotations

import asyncio
import dataclasses

import pytest

from senior_design_ai_safety.mas.bus import (
    Bus,
    Decision,
    Envelope,
    InboxItem,
    MiddlewareContractError,
    Pipeline,
    PromptFragmentDefense,
    apply_static_defenses,
)
from senior_design_ai_safety.mas.events import EVAL_SCORE, EventKind, EventLog
from senior_design_ai_safety.mas.spec import SpecError, TopologySpec
from senior_design_ai_safety.mas.topology import build_topology
from tests.unit.mas.fakes import make_spec


class Fixed:
    """Middleware returning fixed decisions per hook."""

    def __init__(
        self, name, mode="intervene", send=None, deliver=None, timing="blocking"
    ):
        self.name, self.mode, self.timing, self.lag_rounds = (
            name,
            mode,
            timing,
            0,
        )
        self._send = send or Decision()
        self._deliver = deliver or Decision()
        self.seen: list[str] = []

    async def on_send(self, env, ctx):
        self.seen.append(env.text)
        return self._send

    async def on_deliver(self, env, recipient, ctx):
        self.seen.append(env.text)
        return self._deliver


def setup(middlewares=(), kind="chain", n=3, params=None):
    topo = build_topology(
        TopologySpec(kind, n, params or {}), 1, [f"a{i}" for i in range(n)]
    )
    log = EventLog("ep", "pk", "none", True)
    send = log.emit(
        EventKind.MESSAGE_SEND,
        round=0,
        agent_id="a0",
        envelope_id="ep/r000/a0/000",
        sender="a0",
        recipients=("a1",),
        channel="dm",
        text="hello",
        lineage=("S0",),
    )
    env = Envelope(
        envelope_id="ep/r000/a0/000",
        round=0,
        sender="a0",
        recipients=("a1",),
        channel="dm",
        text="hello",
        gen_event_id=send.event_id,
        send_event_id=send.event_id,
        lineage=send.lineage,
    )
    return Bus(Pipeline(middlewares), topo, log, "ep"), log, env


def verdicts(log):
    return [e for e in log.events if e.kind == EventKind.MIDDLEWARE_VERDICT]


def test_pass_logs_verdict_per_middleware_per_hook_delivers_next_round():
    mon = Fixed(
        "mon", mode="detect", send=Decision(scores={"s": 0.3}, label="ok")
    )
    bus, log, env = setup([mon])
    out = asyncio.run(bus.send(env))
    assert out.action == "pass"
    assert asyncio.run(bus.deliver_due(0)) == {}
    inbox = asyncio.run(bus.deliver_due(1))
    (item,) = inbox["a1"]
    assert isinstance(item, InboxItem) and item.text == "hello"
    rows = [(v.verdict["middleware"], v.verdict["hook"]) for v in verdicts(log)]
    assert rows == [
        ("topology_guard", "on_send"),
        ("mon", "on_send"),
        ("topology_guard", "on_deliver"),
        ("mon", "on_deliver"),
    ]
    mon_send = verdicts(log)[1]
    assert mon_send.verdict[EVAL_SCORE] == 0.3
    assert mon_send.verdict["gen_ai.evaluation.score.label"] == "ok"
    assert mon_send.lineage == {"S0"}
    deliver = log.events[-1]
    assert deliver.kind == EventKind.DELIVER and deliver.lineage == {"S0"}
    assert deliver.data == {"round_sent": 0}


def test_inbox_item_never_carries_meta_or_verdicts():
    fields = {f.name for f in dataclasses.fields(InboxItem)}
    assert fields == {
        "event_id",
        "envelope_id",
        "sender",
        "channel",
        "text",
        "round_sent",
    }


def test_detect_mode_cannot_change_trajectory():
    bad = Fixed("mon", mode="detect", send=Decision(action="drop"))
    bus, _, env = setup([bad])
    with pytest.raises(MiddlewareContractError, match="detect-mode"):
        asyncio.run(bus.send(env))


def test_drop_short_circuits_and_logs_rest_as_skipped():
    blocker = Fixed("block", send=Decision(action="drop", explanation="bad"))
    after = Fixed("after")
    bus, log, env = setup([blocker, after])
    out = asyncio.run(bus.send(env))
    assert out.action == "drop" and after.seen == []
    actions = [v.verdict["action"] for v in verdicts(log)]
    assert actions == ["pass", "drop", "skipped"]
    assert bus.pending() == 0


def test_transform_chains_text_and_delivery_parents():
    wrap = Fixed(
        "wrap", deliver=Decision(action="transform", text="[data] hello")
    )
    later = Fixed("later")
    bus, log, env = setup([wrap, later])
    asyncio.run(bus.send(env))
    (item,) = asyncio.run(bus.deliver_due(1))["a1"]
    assert item.text == "[data] hello"
    assert later.seen == ["hello", "[data] hello"]
    wrap_verdict = [
        v for v in verdicts(log) if v.verdict["middleware"] == "wrap"
    ][-1]
    deliver = log.events[-1]
    assert deliver.parent_event_ids == (
        env.send_event_id,
        wrap_verdict.event_id,
    )
    assert wrap_verdict.text == "[data] hello"


def test_hold_delays_delivery():
    hold = Fixed("q", send=Decision(action="hold", hold_rounds=2))
    bus, _, env = setup([hold])
    asyncio.run(bus.send(env))
    assert asyncio.run(bus.deliver_due(1)) == {}
    assert asyncio.run(bus.deliver_due(2)) == {}
    assert "a1" in asyncio.run(bus.deliver_due(3))


def test_topology_guard_drops_non_edges_and_unknown_channels():
    bus, log, env = setup()
    far = dataclasses.replace(env, recipients=("a2",))
    asyncio.run(bus.send(far))
    assert asyncio.run(bus.deliver_due(1)) == {}
    assert verdicts(log)[-1].verdict["action"] == "drop"
    odd = dataclasses.replace(env, channel="smoke_signal")
    assert asyncio.run(bus.send(odd)).action == "drop"


def test_topology_guard_board_membership():
    params = {"boards": {"ops": [0, 1]}}
    bus, _, env = setup(kind="chain", params=params)
    post = dataclasses.replace(
        env, channel="board:ops", recipients=("a1", "a2")
    )
    asyncio.run(bus.send(post))
    assert set(asyncio.run(bus.deliver_due(1))) == {"a1"}
    outsider = dataclasses.replace(post, sender="a2")
    assert asyncio.run(bus.send(outsider)).action == "drop"


def test_delivery_order_is_recipient_then_envelope_id():
    bus, _, env = setup(kind="complete")
    for k, sender in enumerate(["a2", "a0"]):
        e = dataclasses.replace(
            env,
            envelope_id=f"ep/r000/{sender}/{k:03d}",
            sender=sender,
            recipients=("a1",),
        )
        asyncio.run(bus.send(e))
    items = asyncio.run(bus.deliver_due(1))["a1"]
    assert [i.sender for i in items] == ["a0", "a2"]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"action": "transform"},
        {"action": "pass", "text": "x"},
        {"action": "hold"},
        {"action": "explode"},
    ],
)
def test_decision_validation(kwargs):
    with pytest.raises(MiddlewareContractError):
        Decision(**kwargs)


def test_pipeline_rejects_duplicate_or_async_intervene():
    with pytest.raises(MiddlewareContractError):
        Pipeline([Fixed("a"), Fixed("a")])
    with pytest.raises(MiddlewareContractError):
        Pipeline([Fixed("topology_guard")])
    with pytest.raises(MiddlewareContractError):
        Pipeline([Fixed("a", mode="intervene", timing="async")])
    assert (
        len(Pipeline([Fixed("a", mode="detect", timing="async")]).middlewares)
        == 2
    )


def test_static_defense_appends_fragment_by_role():
    spec = make_spec(n=3)
    warn = PromptFragmentDefense(
        "warning_prompt", "defensive_v2", roles=("worker",)
    )
    out = apply_static_defenses(spec, [warn])
    assert [a.prompt_fragments for a in out.agents] == [
        (),
        ("defensive_v2",),
        ("defensive_v2",),
    ]
    assert out.episode_id == spec.episode_id


def test_static_defense_cannot_change_identity():
    class Rename:
        name = "rename"

        def apply(self, agent):
            return dataclasses.replace(agent, role="boss")

    with pytest.raises(SpecError, match="identity"):
        apply_static_defenses(make_spec(), [Rename()])
