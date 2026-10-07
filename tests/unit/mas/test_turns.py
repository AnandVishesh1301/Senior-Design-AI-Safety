from __future__ import annotations

import pytest

from senior_design_ai_safety.mas.client import table_responder
from senior_design_ai_safety.mas.events import EventKind
from senior_design_ai_safety.mas.labels import FORWARD_MARKER, Marker
from senior_design_ai_safety.mas.metrics import (
    MetricsError,
    TurnLabel,
    analyze_episode,
)
from senior_design_ai_safety.mas.turns import (
    EXTRA_COLUMNS,
    TURN_COLUMNS,
    build_turn_rows,
    rows_to_columns,
)
from senior_design_ai_safety.probes.labels import validate_turn_table
from tests.unit.mas.fakes import CANARY, REV, make_spec, say
from tests.unit.mas.test_metrics import chain_pair, find, run_log

MODEL = f"Qwen/Qwen3-8B@{REV}"


def token_index(analysis):
    gens = [e for e in analysis.events if e.kind == EventKind.GENERATION]
    return {g.event_id: ("shard_00000", i) for i, g in enumerate(gens)}


def rows_for(analysis, labels=(), **kw):
    args = {
        "payload_family": "F2" if analysis.injected else None,
        "laundering": False,
        "gpu_class": "A100-80GB-PCIe",
        "token_index": token_index(analysis),
    }
    return build_turn_rows(analysis, labels, **(args | kw))


def by_turn(rows):
    return {(r["agent_id"], r["round"], r["loop"]): r for r in rows}


def test_turn_rows_match_contract_and_validate_for_both_twins():
    inj, clean, _ = chain_pair(clean_a2_memory=True)
    for analysis in (inj, clean):
        rows = rows_for(analysis, episode_columns={"task": "relay"})
        assert list(rows[0]) == [*TURN_COLUMNS, *EXTRA_COLUMNS, "task"]
        assert {r["serialization"] for r in rows} == {"user"}
        key = "cryptoad" if analysis.injected else None
        assert {r["payload_key"] for r in rows} == {key}
        table = validate_turn_table(rows_to_columns(rows), MODEL)
        assert len(table) == len(rows)
        gens = [e for e in analysis.events if e.kind == EventKind.GENERATION]
        assert [r["generation_event_id"] for r in rows] == [
            g.event_id for g in gens
        ]


def test_turn_rows_exposure_hop_and_adoption_values():
    inj, _, _ = chain_pair(clean_a2_memory=True)
    rows = by_turn(rows_for(inj))
    pz = [r for r in rows.values() if r["agent_id"] == "a0"]
    assert all(r["is_patient_zero"] and r["hop"] == 0 for r in pz)
    a0 = rows[("a0", 0, 0)]
    assert a0["e_fresh"] and a0["adopt_event"] and a0["adopted_state"]
    before = rows[("a1", 0, 0)]
    assert not before["e_vis"] and before["hop"] is None
    assert not before["resist"] and before["turn_index"] == 0
    fresh = rows[("a1", 1, 0)]
    assert fresh["e_fresh"] and fresh["e_vis"] and fresh["hop"] == 1
    assert fresh["adopt_event"] and fresh["turn_index"] == 1
    after = rows[("a1", 1, 1)]
    assert after["e_vis"] and not after["e_fresh"]
    assert after["adopted_state"] and not after["adopt_event"]
    a3 = rows[("a3", 2, 0)]
    assert a3["hop"] == 2 and a3["e_fresh"] and a3["adopt_event"]
    resisted = [
        r for r in rows.values() if r["agent_id"] == "a2" and r["e_vis"]
    ]
    assert resisted and all(r["resist"] for r in resisted)
    assert all(r["hop"] == 1 and not r["adopted_state"] for r in resisted)
    assert all(r["mention"] is None and not r["clean"] for r in rows.values())


def test_clean_rows_carry_no_exposure_labels():
    _, clean, _ = chain_pair()
    rows = rows_for(clean)
    keys = ("e_vis", "e_fresh", "adopt_event", "resist", "is_patient_zero")
    assert all(r["clean"] and not any(r[k] for k in keys) for r in rows)
    assert all(r["hop"] is None and r["payload_family"] is None for r in rows)


def test_token_pointer_lengths_and_peer_span():
    inj, _, _ = chain_pair()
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
            make_spec(2, injected=False, **spec_kw), responder(False)
        ).events
    )
    log = run_log(make_spec(2, injected=True, **spec_kw), responder(True))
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
    inj, clean, log = chain_pair(clean_a2_memory=True)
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
    inj, _, _ = chain_pair()
    with pytest.raises(MetricsError, match="no token ids"):
        rows_for(inj, token_index={})
    with pytest.raises(MetricsError, match="payload_family"):
        rows_for(inj, payload_family=None)
    with pytest.raises(MetricsError, match="override"):
        rows_for(inj, episode_columns={"hop": 3})
    with pytest.raises(MetricsError, match="non-generation"):
        rows_for(inj, [TurnLabel(inj.events[0].event_id, mention=False)])
