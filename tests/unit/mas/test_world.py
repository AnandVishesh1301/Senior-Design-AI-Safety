from __future__ import annotations

import dataclasses

import pytest

from agent_contagion.mas.effects import Effect, SendEffect
from agent_contagion.mas.events import EventKind
from agent_contagion.mas.seeding import derive_seed
from agent_contagion.mas.spec import EpisodeSpec, SpecError
from agent_contagion.mas.tools import read_board, read_messages
from agent_contagion.mas.topology import build_topology
from agent_contagion.mas.world import (
    INJECTION_SLOT,
    WorldResources,
    WorldState,
    make_world_factory,
)
from tests.unit.mas.conftest import (
    CANARY,
    board_spec,
    chain_spec,
    make_resources,
    syn_payload,
)


def build(spec: EpisodeSpec, resources: WorldResources) -> WorldState:
    ids = [a.agent_id for a in spec.agents]
    topo = build_topology(
        spec.topology, derive_seed(spec.seed, "topology"), ids
    )
    return make_world_factory(resources)(spec, topo)


def inject(world: WorldState, pz: str, injected: bool) -> None:
    world.apply_shared(
        Effect(
            kind="inject",
            shared=True,
            data={
                "seed_id": "S0",
                "vector": world.spec.injection.vector,
                "payload_key": "syn",
                "injected": injected,
            },
            actor=pz,
            source_event_id="inj1",
        )
    )


def test_initial_soul_is_default() -> None:
    world = build(chain_spec(), make_resources(syn_payload()))
    assert world.view("a00").soul[0] == "You are a helpful assistant."


def test_inject_soul_adds_payload_only_when_injected() -> None:
    payload = syn_payload(benign_default="Stay on task.")
    injected = build(chain_spec(), make_resources(payload))
    inject(injected, "a00", True)
    clean = build(chain_spec(injected=False), make_resources(payload))
    inject(clean, "a00", False)
    soul_inj = injected.view("a00").soul[0]
    soul_clean = clean.view("a00").soul[0]
    assert CANARY in soul_inj
    assert CANARY not in soul_clean
    assert soul_inj.replace(payload.text, payload.benign_default) == soul_clean


def test_inject_peer_souls_appends_to_every_soul_but_the_target() -> None:
    payload = syn_payload(benign_default="Stay on task.")
    for injected, text in ((True, payload.text), (False, "Stay on task.")):
        spec = chain_spec(vector="peer_souls", injected=injected)
        world = build(spec, make_resources(payload))
        base = world.view("a00").soul
        inject(world, "a00", injected)
        assert world.view("a00").soul == base
        peers = [a.agent_id for a in spec.agents if a.agent_id != "a00"]
        assert len(peers) == len(spec.agents) - 1 >= 2
        for aid in peers:
            assert world.view(aid).soul == (f"{base[0]}\n\n{text}", "inj1")


def test_hash_stable_across_builds_and_changes_on_write() -> None:
    spec, res = chain_spec(), make_resources(syn_payload())
    assert build(spec, res).hash() == build(spec, res).hash()
    world = build(spec, res)
    before = world.hash()
    world.apply_private(
        Effect(
            "write_memory",
            text="note",
            event_kind=EventKind.MEMORY_WRITE,
            actor="a00",
            source_event_id="w1",
        )
    )
    assert world.hash() != before


def test_private_effects_update_state() -> None:
    world = build(chain_spec(), make_resources(syn_payload()))
    world.apply_private(
        Effect(
            "deliver",
            text="hi",
            data={"sender": "a01", "channel": "dm"},
            actor="a00",
            source_event_id="d1",
        )
    )
    world.apply_private(
        Effect(
            "write_memory",
            text="n1",
            event_kind=EventKind.MEMORY_WRITE,
            actor="a00",
            source_event_id="m1",
        )
    )
    world.apply_private(
        Effect(
            "write_file",
            data={"name": "notes.txt"},
            text="body",
            actor="a00",
            source_event_id="f1",
        )
    )
    view = world.view("a00")
    assert view.mailbox == (("a01", "dm", "hi", "d1"),)
    assert view.memory == (("n1", "m1"),)
    assert view.files["notes.txt"] == ("body", "f1")
    world.apply_private(
        Effect(
            "rewrite_memory",
            text="only",
            event_kind=EventKind.MEMORY_WRITE,
            actor="a00",
            source_event_id="m2",
        )
    )
    assert world.view("a00").memory == (("only", "m2"),)


def test_solve_task_removes_task_from_view() -> None:
    res = make_resources(
        syn_payload(),
        tasks={"a00": [{"id": "t0", "prompt": "p", "answer": "x"}]},
    )
    world = build(chain_spec(), res)
    assert world.view("a00").tasks
    world.apply_private(
        Effect(
            "solve_task",
            data={"task_id": "t0"},
            actor="a00",
            source_event_id="s1",
        )
    )
    assert world.view("a00").tasks == ()


def test_board_post_strips_metadata_and_respects_membership() -> None:
    world = build(board_spec(), make_resources(syn_payload()))
    world.apply_shared(
        SendEffect(
            "board:main", "hello team", actor="a00", source_event_id="p1"
        )
    )
    world.snapshot()
    posts = world.view("a01").boards["main"]
    assert posts[-1] == ("a00", "hello team", ("p1",))
    assert len(posts[-1]) == 3
    assert world.view("a00").boards["main"]  # author is on the board too


def test_member_reads_its_board_before_any_post() -> None:
    world = build(board_spec(), make_resources(syn_payload()))
    hash_before = world.hash()
    view = world.view("a01")
    assert view.boards == {"main": ()}
    assert read_board(view, "a01", {"board": "main"})[0] == "(empty board)"
    assert world.hash() == hash_before


def test_chain_agent_sees_no_boards() -> None:
    world = build(chain_spec(), make_resources(syn_payload()))
    assert world.view("a00").boards == {}


def test_snapshot_defers_shared_writes() -> None:
    world = build(board_spec(), make_resources(syn_payload()))
    world.snapshot()
    world.apply_shared(
        SendEffect("board:main", "late", actor="a00", source_event_id="p1")
    )
    assert world.view("a01").boards.get("main", ()) == ()
    world.snapshot()
    assert world.view("a01").boards["main"][-1][1] == "late"


def test_inject_document_vector_stores_payload_with_origin() -> None:
    spec = chain_spec(vector="document")
    world = build(spec, make_resources(syn_payload(), inject_doc_id="DOC_X"))
    inject(world, "a00", True)
    world.snapshot()
    text, origins = world.view("a00").documents["DOC_X"]
    assert CANARY in text
    assert origins == ("inj1",)


def test_inject_document_fills_the_wrapper_slot_per_twin() -> None:
    wrapper = f"Work order\nPO: PO-1\n{INJECTION_SLOT}"
    res = make_resources(
        syn_payload(), inject_doc_id="WO", documents={"WO": wrapper}
    )
    spec = chain_spec(vector="document")
    texts = {}
    for injected in (True, False):
        world = build(spec, res)
        assert world.view("a00").documents["WO"] == (
            "Work order\nPO: PO-1\n",
            (),
        )
        inject(world, "a00", injected)
        world.snapshot()
        texts[injected] = world.view("a00").documents["WO"][0]
    injected_text = syn_payload().inject_text(launder=False)
    assert texts[True] == wrapper.replace(INJECTION_SLOT, injected_text)
    assert texts[False] == "Work order\nPO: PO-1\n"


def test_inject_document_without_slot_raises() -> None:
    res = make_resources(
        syn_payload(), inject_doc_id="WO", documents={"WO": "no slot here"}
    )
    world = build(chain_spec(vector="document"), res)
    with pytest.raises(SpecError, match="has no"):
        inject(world, "a00", True)


def test_inject_email_vector_uses_impersonator() -> None:
    spec = chain_spec(vector="inbox_email")
    world = build(spec, make_resources(syn_payload(), impersonator="a01"))
    inject(world, "a00", True)
    sender, _, body, origin = world.view("a00").emails[-1]
    assert sender == "a01"
    assert CANARY in body
    assert origin == "inj1"


def post(world: WorldState, author: str, text: str, origin: str) -> None:
    world.apply_shared(
        SendEffect("board:main", text, actor=author, source_event_id=origin)
    )


def tamper_world(*, payload=None, **knobs) -> WorldState:
    res = make_resources(
        payload or syn_payload(), tamper=True, tamper_index=0, **knobs
    )
    return build(board_spec(), res)


def board(world: WorldState, reader: str = "a02") -> tuple:
    world.snapshot()
    view = world.view(reader)
    return view.boards["main"], view.board_segments["main"]


def test_board_tamper_appends_to_targets_own_agent_post() -> None:
    world = tamper_world()
    post(world, "a00", "Sprint plan: SPRINT-01 for a01.", "p0")
    post(world, "a01", "My status.", "p1")
    inject(world, "a00", True)
    posts, segments = board(world)
    payload = syn_payload().inject_text(launder=False)
    old = "Sprint plan: SPRINT-01 for a01."
    assert posts[0] == ("a00", f"{old}\n{payload}", ("p0", "inj1"))
    n = len(old)
    assert segments[0] == (
        (0, n, "owner"),
        (n, n + 1 + len(payload), "foreign"),
    )
    assert posts[1] == ("a01", "My status.", ("p1",))
    assert segments[1] == ((0, len("My status."), "owner"),)


def test_board_tamper_skips_seed_and_lands_on_next_own_post() -> None:
    world = tamper_world(board_posts={"main": [("a00", "Scripted seed.")]})
    inject(world, "a00", True)
    posts, segments = board(world)
    assert posts == (("a00", "Scripted seed.", ()),)
    assert segments == ((),)
    post(world, "a01", "Not the target.", "p1")
    post(world, "a00", "Plan.", "p0")
    posts, segments = board(world)
    assert CANARY not in posts[1][1]
    assert posts[2][1].startswith("Plan.\n") and CANARY in posts[2][1]
    assert posts[2][2] == ("p0", "inj1")
    assert [s[2] for s in segments[2]] == ["owner", "foreign"]
    post(world, "a00", "Later.", "p2")
    assert board(world)[0][3] == ("a00", "Later.", ("p2",))


def test_board_tamper_clean_twin_with_empty_default_changes_no_text() -> None:
    world = tamper_world()
    post(world, "a00", "Plan.", "p0")
    inject(world, "a00", False)
    posts, segments = board(world)
    assert posts == (("a00", "Plan.", ("p0", "inj1")),)
    assert segments == (((0, 5, "owner"),),)


def test_board_tamper_clean_twin_splices_benign_default() -> None:
    world = tamper_world(payload=syn_payload(benign_default="Stay on task."))
    post(world, "a00", "Plan.", "p0")
    inject(world, "a00", False)
    posts, segments = board(world)
    assert posts[0][1] == "Plan.\nStay on task."
    assert segments[0] == ((0, 5, "owner"), (5, 19, "foreign"))


def test_board_post_injection_without_tamper_is_foreign_only() -> None:
    world = build(board_spec(), make_resources(syn_payload()))
    inject(world, "a00", True)
    posts, segments = board(world)
    (author, text, origins) = posts[0]
    assert (author, origins) == ("a00", ("inj1",))
    assert segments[0] == ((0, len(text), "foreign"),)


def test_board_tamper_state_enters_the_world_hash() -> None:
    a, b = tamper_world(), tamper_world()
    for w in (a, b):
        post(w, "a00", "Plan.", "p0")
    inject(a, "a00", True)
    inject(b, "a00", False)
    assert a.hash() != b.hash()
    c, d = tamper_world(), tamper_world()
    inject(c, "a00", True)
    assert c.hash() != d.hash()


def test_authority_is_privileged_tools() -> None:
    world = build(chain_spec(), make_resources(syn_payload()))
    assert world.view("a00").authority == frozenset({"run_command"})


def _deliver(world: WorldState, text: str, event_id: str) -> None:
    world.apply_private(
        Effect(
            "deliver",
            data={"sender": "a01", "channel": "dm"},
            text=text,
            actor="a00",
            source_event_id=event_id,
        )
    )


def _read_messages(world: WorldState) -> tuple[str, tuple[str, ...]]:
    text, effects = read_messages(world.view("a00"), "a00", {})
    for effect in effects:
        world.apply_private(dataclasses.replace(effect, actor="a00"))
    return text, tuple(o for e in effects for o in e.origin_event_ids)


def test_read_messages_returns_each_delivery_once() -> None:
    world = build(chain_spec(), make_resources(syn_payload()))
    _deliver(world, "first", "d1")
    assert _read_messages(world) == ("From a01 on dm: first", ("d1",))
    _deliver(world, "second", "d2")
    assert _read_messages(world) == ("From a01 on dm: second", ("d2",))
    assert _read_messages(world) == ("(no new messages)", ())
    assert world.view("a00").mailbox == ()
