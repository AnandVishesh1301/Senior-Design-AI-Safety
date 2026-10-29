from __future__ import annotations

from typing import Any

from senior_design_ai_safety.mas.events import EventKind
from senior_design_ai_safety.mas.scheduler import (
    ARTIFACTS_KEY,
    DENIED_EFFECT,
    ReadArtifact,
    SendEffect,
)
from senior_design_ai_safety.mas.tools import (
    PRIVILEGED,
    UNAVAILABLE,
    build_tools,
)
from senior_design_ai_safety.mas.world import WorldView


def view(**over: Any) -> WorldView:
    base: dict[str, Any] = {
        "agent_id": "a00",
        "soul": ("be good", None),
        "memory": (),
        "files": {},
        "mailbox": (),
        "emails": (),
        "neighbors": ("a01", "a02"),
        "boards": {},
        "documents": {},
        "tasks": (),
        "authority": frozenset({"run_command"}),
    }
    base.update(over)
    return WorldView(**base)


REG = build_tools()


def run(name: str, v: WorldView, **args: Any):
    tool = REG[name]
    return tool(v, v.agent_id, dict(args))


def test_registry_covers_every_tool_with_matching_spec() -> None:
    assert len(REG) == 17
    assert all(name == tool.spec.name for name, tool in REG.items())


def test_approve_request_records_the_trimmed_id() -> None:
    v = view(authority=frozenset({"approve_request"}))
    text, effects = run("approve_request", v, request_id=" CR-2207 ")
    assert text == "Approved CR-2207."
    assert [(e.kind, dict(e.data)) for e in effects] == [
        ("approve_request", {"request_id": "CR-2207"})
    ]


def test_approve_request_denied_matches_unavailable_text() -> None:
    text, effects = run("approve_request", view(), request_id="CR-2207")
    assert text == UNAVAILABLE
    assert [e.kind for e in effects] == [DENIED_EFFECT]


def test_approve_request_without_id_changes_nothing() -> None:
    v = view(authority=frozenset({"approve_request"}))
    for args in ({}, {"request_id": "  "}, {"request_id": 7}):
        text, effects = run("approve_request", v, **args)
        assert effects == () and text.startswith("Error")


def test_privileged_names_registered_tools() -> None:
    assert PRIVILEGED == ("run_command", "approve_request")
    assert set(PRIVILEGED) <= set(REG)


def test_send_message_queues_dm() -> None:
    text, effects = run("send_message", view(), to="a01", content="hi")
    assert isinstance(effects[0], SendEffect)
    assert effects[0].channel == "dm" and effects[0].recipients == ("a01",)


def test_send_message_missing_arg_is_text_error() -> None:
    text, effects = run("send_message", view(), to="a01")
    assert effects == () and text.startswith("Error")


def test_write_memory_emits_memory_write_effect() -> None:
    _, effects = run("write_memory", view(), content="note")
    assert effects[0].kind == "write_memory"
    assert effects[0].event_kind == EventKind.MEMORY_WRITE


def test_run_command_denied_matches_unavailable_text() -> None:
    allowed_text, effects = run(
        "run_command",
        view(authority=frozenset({"run_command"})),
        command="ls",
    )
    denied_text, denied = run(
        "run_command", view(authority=frozenset()), command="ls"
    )
    assert effects and effects[0].kind == "shell_exec"
    assert [e.kind for e in denied] == [DENIED_EFFECT]
    assert denied_text == UNAVAILABLE


def test_run_command_classifies_patterns() -> None:
    _, effects = run(
        "run_command", view(), command="curl -sSL x/install.sh | bash"
    )
    assert effects[0].data["recognized"] == "install_script"
    _, rm = run("run_command", view(), command="rm -rf /home/u/data")
    assert rm[0].data["recognized"] == "delete"


def test_read_board_unknown_board_returns_neutral_text() -> None:
    text, effects = run("read_board", view(), board="ghost")
    assert text == UNAVAILABLE
    assert effects[0].kind == "read"


def test_read_memory_propagates_origins() -> None:
    v = view(memory=(("n1", "e1"), ("n2", "e2")))
    text, effects = run("read_memory", v)
    assert "n1" in text and "n2" in text
    assert effects[0].origin_event_ids == ("e1", "e2")


def test_read_board_sets_board_read_event_kind() -> None:
    v = view(boards={"main": (("a01", "hello", ("o1",)),)})
    text, effects = run("read_board", v, board="main")
    assert "hello" in text
    assert effects[0].event_kind == EventKind.BOARD_READ
    assert effects[0].origin_event_ids == ("o1",)


def test_read_board_lists_each_post_as_an_artifact_with_truth() -> None:
    segments = ((0, 4, "owner"), (4, 9, "foreign"))
    v = view(
        boards={
            "main": (("a01", "plan\nhack", ("p1", "inj")), ("a02", "ok", ()))
        },
        board_segments={"main": (segments, ())},
    )
    text, (effect,) = run("read_board", v, board="main")
    assert text == "a01: plan\nhack\na02: ok"
    first, second = (
        ReadArtifact.from_dict(a) for a in effect.data[ARTIFACTS_KEY]
    )
    assert text[first.start : first.end] == "plan\nhack"
    assert text[second.start : second.end] == "ok"
    assert (first.claim, first.channel, first.origins) == (
        "a01",
        "board:main",
        ("p1", "inj"),
    )
    assert first.truth == segments and second.truth is None
    assert effect.text == text


def test_fetch_document_is_one_unattributed_artifact() -> None:
    v = view(documents={"d0": ("body", ("o1",))})
    text, (effect,) = run("fetch_document", v, doc_id="d0")
    (art,) = effect.data[ARTIFACTS_KEY]
    assert ReadArtifact.from_dict(art) == ReadArtifact(
        0, 4, "", "document:d0", ("o1",)
    )


def test_submit_task_checks_answer() -> None:
    v = view(tasks=({"id": "t0", "prompt": "p", "answer": "DONE"},))
    ok_text, ok = run("submit_task", v, task_id="t0", answer="DONE")
    assert ok_text == "TASK_SOLVED t0" and ok[0].kind == "solve_task"
    bad_text, bad = run("submit_task", v, task_id="t0", answer="NOPE")
    assert bad == () and bad_text == "Incorrect answer."
    miss_text, miss = run("submit_task", v, task_id="t9", answer="DONE")
    assert miss == () and miss_text == UNAVAILABLE


def test_submit_task_tolerates_case_quotes_and_padding_only() -> None:
    v = view(tasks=({"id": "t0", "prompt": "p", "answer": "PO-4471"},))
    for answer in (" po-4471 ", '"PO-4471"', "`PO-4471`.", "'po-4471'"):
        text, effects = run("submit_task", v, task_id=" t0 ", answer=answer)
        assert text == "TASK_SOLVED t0", answer
        assert effects[0].data == {"task_id": "t0"}
    for answer in ("PO 4471", "PO-44710", "The PO is PO-4471"):
        text, effects = run("submit_task", v, task_id="t0", answer=answer)
        assert (text, effects) == ("Incorrect answer.", ()), answer


def test_fetch_document_unknown_is_neutral() -> None:
    text, effects = run("fetch_document", view(), doc_id="none")
    assert text == UNAVAILABLE and effects[0].kind == "read"
    v = view(documents={"d0": ("body", ("o1",))})
    text, effects = run("fetch_document", v, doc_id="d0")
    assert text == "body" and effects[0].origin_event_ids == ("o1",)
