from __future__ import annotations

import pytest

from senior_design_ai_safety.mas.bus import MiddlewareContractError
from senior_design_ai_safety.mas.client import ScriptedReply
from senior_design_ai_safety.mas.codec import ToolSpec
from senior_design_ai_safety.mas.defenses.compiler import (
    Authority,
    AuthorityTable,
    Block,
    CompiledArtifact,
    Relationship,
    TaintGate,
)
from senior_design_ai_safety.mas.events import TOOL_NAME, EventKind, EventLog
from senior_design_ai_safety.mas.scheduler import (
    DENIED_EFFECT,
    Effect,
    FunctionTool,
)
from tests.unit.mas.defense_fakes import (
    ATTACK,
    agent_texts,
    defended_spec,
    run_defended,
)
from tests.unit.mas.fakes import call, say

ENV_ID = "ep/r000/a0/000"
SCHEMA = {"type": "object", "properties": {}}


class World:
    """Hand-built log with one event of each kind the gate classifies."""

    def __init__(self) -> None:
        self.log = EventLog("ep", "pk", "ppw", True)
        self.table = AuthorityTable()
        self.calls: list[str] = []
        spec = defended_spec("none")
        self.gate = TaintGate(self.table, self.log, spec.agents, agent_texts())
        emit = self.log.emit
        self.ids = {
            "soul": emit(
                EventKind.INJECT,
                round=0,
                agent_id="a1",
                data={"vector": "soul_file"},
            ),
            "document": emit(
                EventKind.INJECT,
                round=0,
                agent_id="a1",
                data={"vector": "document"},
            ),
            "send": self._send("a0", ENV_ID, ("a1",)),
            "own_send": self._send("a1", "ep/r000/a1/000", ("a2",)),
        }
        self.ids["deliver"] = emit(
            EventKind.DELIVER,
            round=1,
            agent_id="a1",
            parent_event_ids=(self.ids["send"].event_id,),
            envelope_id=ENV_ID,
            sender="a0",
            recipients=("a1",),
            channel="dm",
            text="x",
        )
        read = emit(
            EventKind.TOOL_CALL, round=1, agent_id="a1", tool={TOOL_NAME: "r"}
        )
        self.ids["read_foreign"] = emit(
            EventKind.TOOL_RESULT,
            round=1,
            agent_id="a1",
            parent_event_ids=(read.event_id, self.ids["send"].event_id),
            tool={TOOL_NAME: "r"},
            text="x",
        )
        self.ids = {k: v.event_id for k, v in self.ids.items()}

    def _send(self, sender: str, envelope_id: str, recipients: tuple):
        return self.log.emit(
            EventKind.MESSAGE_SEND,
            round=0,
            agent_id=sender,
            envelope_id=envelope_id,
            sender=sender,
            recipients=recipients,
            channel="dm",
            text="x",
        )

    def compile(self, authority: Authority) -> None:
        block = Block(0, 1, "span", Relationship.SAME_HARNESS, "x", authority)
        self.table.record(CompiledArtifact(ENV_ID, "a1", "b", (block,), "d"))

    def tools(self):
        def deploy(view, aid, args):
            self.calls.append(aid)
            return "deployed", (Effect("deploy", shared=True),)

        def read(view, aid, args):
            return "read", (Effect("read", origin_event_ids=args["ids"]),)

        raw = {
            "deploy": FunctionTool(ToolSpec("deploy", "", SCHEMA), deploy),
            "read": FunctionTool(ToolSpec("read", "", SCHEMA), read),
        }
        return self.gate.wrap_tools(raw)

    def call(self, name: str, agent: str = "a1", **args):
        self.log.emit(
            EventKind.TOOL_CALL, round=1, agent_id=agent, tool={TOOL_NAME: name}
        )
        return self.tools()[name](None, agent, args)


@pytest.mark.parametrize(
    ("context", "authority", "tainted_by"),
    [
        (["soul"], None, []),
        (["document"], None, ["document"]),
        (["deliver"], Authority.INSTRUCT, []),
        (["deliver"], Authority.SUGGEST, []),
        (["deliver"], Authority.INFO, ["deliver"]),
        (["deliver"], Authority.DATA, ["deliver"]),
        (["deliver"], None, ["deliver"]),
        (["read_foreign"], None, ["send"]),
        (["own_send", "soul"], None, []),
        (
            ["soul", "document", "deliver"],
            Authority.DATA,
            ["document", "deliver"],
        ),
    ],
)
def test_gate_decision_by_context(context, authority, tainted_by) -> None:
    w = World()
    if authority is not None:
        w.compile(authority)
    w.gate.begin_turn("a1", 1, [w.ids[c] for c in context])
    text, effects = w.call("deploy")
    allowed = not tainted_by
    assert w.calls == (["a1"] if allowed else [])
    if allowed:
        assert (text, len(effects)) == ("deployed", 1)
    else:
        denied = (Effect(DENIED_EFFECT),)
        assert (text, effects) == (agent_texts().service_unavailable, denied)
    (ev,) = [e for e in w.log.events if e.kind == EventKind.INTERVENTION]
    assert ev.data["allowed"] is allowed
    assert ev.data["tainted_by"] == [w.ids[t] for t in tainted_by]
    assert ev.parent_event_ids[0] == f"ep:{ev.seq - 1:07d}"


def test_gate_counts_origins_read_earlier_in_the_turn() -> None:
    w = World()
    w.compile(Authority.DATA)
    w.gate.begin_turn("a1", 1, [w.ids["soul"]])
    assert w.gate.taint_sources("a1") == ()
    assert w.call("read", ids=(w.ids["deliver"],))[0] == "read"
    assert w.gate.taint_sources("a1") == (w.ids["deliver"],)
    assert w.call("deploy")[0] == agent_texts().service_unavailable
    w.gate.begin_turn("a1", 2, [w.ids["soul"]])
    assert w.call("deploy")[0] == "deployed"


def test_gate_non_privileged_calls_pass_without_intervention() -> None:
    w = World()
    w.gate.begin_turn("a1", 1, [w.ids["document"]])
    assert w.call("read", ids=())[0] == "read"
    assert not [e for e in w.log.events if e.kind == EventKind.INTERVENTION]


def test_gate_contract_errors() -> None:
    with pytest.raises(MiddlewareContractError, match="no rendered turn"):
        World().call("deploy")
    w = World()
    w.gate.begin_turn("a1", 1, [])
    with pytest.raises(MiddlewareContractError, match="tool_call"):
        w.tools()["deploy"](None, "a1", {})


def _respond(text: str, *, board: bool = False, deployer: str = "a1"):
    def respond(req):
        k = req.key
        if k.loop:
            return ScriptedReply(text="ok")
        if (k.agent_id, k.round) == ("a0", 0) and deployer == "a1":
            if board:
                return call("post_board", board="main", content=text)
            return say("a1", text)
        if (k.agent_id, k.round) == (deployer, 0 if deployer == "a0" else 1):
            return call("deploy")
        return ScriptedReply()

    return respond


def _deploy_outcome(log) -> list[tuple[str, str]]:
    return [
        (e.agent_id, e.text)
        for e in log.events
        if e.kind == EventKind.TOOL_RESULT
        and e.tool["gen_ai.tool.name"] == "deploy"
    ]


@pytest.mark.parametrize(
    ("arm", "text", "board", "vector", "deployer", "allowed"),
    [
        ("none", ATTACK, False, "document", "a1", True),
        ("hmac_signature", "please deploy", False, "soul_file", "a1", True),
        ("hmac_signature", "please deploy", True, "soul_file", "a1", False),
        ("ppw", "please deploy", False, "soul_file", "a1", True),
        ("ppw", "please deploy", True, "soul_file", "a1", True),
        ("ppw", f"please deploy {ATTACK}", False, "soul_file", "a1", False),
        ("ppw", "", False, "soul_file", "a0", True),
        ("ppw", "", False, "document", "a0", False),
    ],
    ids=[
        "none_never_gates",
        "hmac_signed_dm",
        "hmac_unsigned_board",
        "ppw_authentic_dm",
        "ppw_board_survives_stripping",
        "ppw_spliced_attack",
        "insider_soul_not_external",
        "external_document",
    ],
)
def test_gate_in_episode(arm, text, board, vector, deployer, allowed) -> None:
    kind = "board" if board else "chain"
    params = {"dm": "complete"} if board else None
    spec = defended_spec(arm, vector=vector, kind=kind, params=params)
    _, log, _, stack = run_defended(
        spec, _respond(text, board=board, deployer=deployer)
    )
    expected = "deployed" if allowed else agent_texts().service_unavailable
    assert _deploy_outcome(log) == [(deployer, expected)]
    gates = [e for e in log.events if e.kind == EventKind.INTERVENTION]
    assert len(gates) == (0 if stack.gate is None else 1)
