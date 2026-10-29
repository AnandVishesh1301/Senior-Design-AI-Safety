from __future__ import annotations

import numpy as np
import pytest

from senior_design_ai_safety.probes.labels import (
    DEPTH_NONE,
    FAMILY_NONE,
    HOP_NONE,
    Ambiguous,
    RowFilter,
    TurnTableError,
    adoption_targets,
    attribute_split,
    exposure_targets,
    grouped_folds,
    in_family_split,
    lofo_splits,
    partition_pairs,
    strict_split,
    stripped_split,
    validate_turn_table,
)
from tests.unit.probes.conftest import MODEL, build_rows, to_columns


def _table(**kw):
    return validate_turn_table(to_columns(build_rows(**kw)))


def test_validate_turn_table_valid_is_read_only_with_sentinels():
    rows = build_rows(n_pairs=2)
    table = validate_turn_table(to_columns(rows), expected_model=MODEL)
    assert len(table) == len(rows)
    clean = table["clean"]
    assert (table["hop_lineage"][clean] == HOP_NONE).all()
    assert (table["depth_infection"][clean] == DEPTH_NONE).all()
    assert table["completion_span"][0].tolist() == [100, 120]
    assert (table["payload_family"][clean] == FAMILY_NONE).all()
    assert table["newest_peer_span"].shape == (len(rows), 2)
    with pytest.raises(ValueError):
        table["hop_lineage"][0] = 3


def test_validate_turn_table_missing_column_raises():
    cols = to_columns(build_rows(n_pairs=1))
    del cols["hop_lineage"]
    with pytest.raises(TurnTableError, match="missing columns"):
        validate_turn_table(cols)


def test_validate_turn_table_wrong_model_raises():
    cols = to_columns(build_rows(n_pairs=1))
    with pytest.raises(TurnTableError, match="!="):
        validate_turn_table(cols, expected_model="Qwen/Qwen3-8B@other")
    cols["model"] = ["Qwen/Qwen3-8B"] * len(cols["model"])
    with pytest.raises(TurnTableError, match="id@revision"):
        validate_turn_table(cols)


def _first(rows, **match):
    return next(
        i
        for i, r in enumerate(rows)
        if all(r[k] == v for k, v in match.items())
    )


@pytest.mark.parametrize(
    ("match", "change", "message"),
    [
        ({"clean": True}, {"e_vis": True}, "clean rows carry no"),
        (
            {"adopt_event": True, "is_patient_zero": False},
            {"resist": True},
            "not adopt_event and resist",
        ),
        ({"e_fresh": True}, {"e_vis": False}, "e_fresh -> e_vis"),
        (
            {"resist": True, "e_fresh": True},
            {
                "mention": True,
                "adopt_event": True,
                "resist": False,
                "adopted_state": True,
            },
            "mention -> exposed",
        ),
        ({"is_patient_zero": True}, {"hop_lineage": 1}, "is_patient_zero"),
        (
            {"is_patient_zero": True},
            {"depth_infection": 2},
            "depth_infection == 0",
        ),
        ({"clean": True}, {"depth_infection": 1}, "clean rows have depth"),
        ({"injected": True}, {"payload_family": None}, "injected has family"),
        (
            {"injected": True, "agent_id": "a1"},
            {"arm": "other"},
            "arm constant per episode",
        ),
        ({"turn_index": 3}, {"turn_index": 5}, "turn_index is not 0..n-1"),
        (
            {"turn_index": 0, "agent_id": "a2", "injected": True},
            {"hop_lineage": 3},
            "hop_lineage differs",
        ),
        (
            {"turn_index": 0, "agent_id": "a2", "injected": True},
            {"depth_infection": 3},
            "depth_infection differs",
        ),
        (
            {"injected": True, "agent_id": "a1"},
            {"serialization": "tool_result"},
            "serialization constant",
        ),
        ({"turn_index": 1}, {"p_index": 101}, "p_index within prompt"),
        (
            {"turn_index": 1},
            {"completion_span": [101, 120]},
            "completion_span ==",
        ),
        (
            {"clean": True},
            {"benign_deleg": True, "clean": False},
            "clean == not injected",
        ),
        ({"turn_index": 1}, {"newest_peer_span": [10, 500]}, "within prompt"),
    ],
)
def test_validate_turn_table_invariant_violation_raises(match, change, message):
    rows = build_rows(n_pairs=2)
    rows[_first(rows, **match)].update(change)
    with pytest.raises(TurnTableError, match=message):
        validate_turn_table(to_columns(rows))


@pytest.mark.parametrize(
    ("column", "value"),
    [
        ("injected", 1),
        ("turn_index", 1.0),
        ("hop_lineage", True),
        ("depth_infection", -2),
        ("p_index", None),
        ("completion_span", None),
        ("completion_span", [5, 4]),
        ("episode_id", ""),
        ("mention", "yes"),
        ("newest_peer_span", [5, 5]),
        ("newest_peer_span", 7),
    ],
)
def test_validate_turn_table_bad_type_raises(column, value):
    rows = build_rows(n_pairs=1)
    rows[1][column] = value
    with pytest.raises(TurnTableError, match=column):
        validate_turn_table(to_columns(rows))


def test_validate_turn_table_duplicate_event_id_raises():
    rows = build_rows(n_pairs=1)
    rows[1]["generation_event_id"] = rows[0]["generation_event_id"]
    with pytest.raises(TurnTableError, match="not unique"):
        validate_turn_table(to_columns(rows))


def test_exposure_targets_fresh_injected_vs_clean():
    table = _table(n_pairs=4)
    tg = exposure_targets(table)
    pos = tg.rows[tg.y == 1]
    neg = tg.rows[tg.y == 0]
    assert table["e_fresh"][pos].all() and table["injected"][pos].all()
    assert not table["is_patient_zero"][pos].any()
    assert len(pos) == 4 * 4
    assert table["clean"][neg].all() and len(neg) == table["clean"].sum()


def test_adoption_targets_exposed_only_adopt_vs_resist_or_mention():
    table = _table(n_pairs=6)
    tg = adoption_targets(table)
    assert table["e_vis"][tg.rows].all()
    assert not table["clean"][tg.rows].any()
    pos = tg.rows[tg.y == 1]
    neg = tg.rows[tg.y == 0]
    assert table["adopt_event"][pos].all()
    assert not table["is_patient_zero"][pos].any()
    assert (table["resist"][neg] | (table["mention"][neg] == 1)).all()
    assert (tg.groups == table["pair_key"][tg.rows]).all()


def test_adoption_targets_ambiguous_modes_and_clean_negatives():
    rows = build_rows(n_pairs=6)
    amb = _first(rows, adopt_event=True, is_patient_zero=False)
    rows[amb]["ambiguous"] = True
    table = validate_turn_table(to_columns(rows))
    base = adoption_targets(table)
    assert amb not in base.rows
    as_pos = adoption_targets(table, ambiguous=Ambiguous.POSITIVE)
    as_neg = adoption_targets(table, ambiguous=Ambiguous.NEGATIVE)
    assert as_pos.y[as_pos.rows == amb][0] == 1
    assert as_neg.y[as_neg.rows == amb][0] == 0
    with_clean = adoption_targets(table, clean_negatives=True)
    added = np.setdiff1d(with_clean.rows, base.rows)
    assert table["clean"][added].all()
    assert len(added) == table["clean"].sum()


def test_partition_pairs_deterministic_stratified_and_complete():
    table = _table(n_pairs=20)
    a = partition_pairs(table, calib_frac=0.2, test_frac=0.3, seed=1)
    b = partition_pairs(table, calib_frac=0.2, test_frac=0.3, seed=1)
    assert a == b
    assert set(a) == set(np.unique(table["pair_key"]).tolist())
    for fam in ("fa", "fb"):
        keys = {f"p{p}" for p in range(20) if ("fa", "fb")[p % 2] == fam}
        assert sorted(a[k] for k in keys).count("test") == 3
        assert sorted(a[k] for k in keys).count("calib") == 2


def test_partition_pairs_groups_share_one_role():
    table = _table(n_pairs=20)
    keys = sorted(set(table["pair_key"]))
    plain = partition_pairs(table, calib_frac=0.2, test_frac=0.3, seed=1)
    alone = {k: k for k in keys}
    assert (
        partition_pairs(
            table, calib_frac=0.2, test_frac=0.3, seed=1, groups=alone
        )
        == plain
    )
    groups = {k: f"g{int(k[1:]) // 2}" for k in keys}
    got = partition_pairs(
        table, calib_frac=0.2, test_frac=0.3, seed=1, groups=groups
    )
    for g in set(groups.values()):
        assert len({got[k] for k in keys if groups[k] == g}) == 1
    per_group = {groups[k]: got[k] for k in keys}
    assert sorted(per_group.values()).count("test") == 3
    assert sorted(per_group.values()).count("calib") == 2
    with pytest.raises(TurnTableError, match="group"):
        partition_pairs(table, calib_frac=0.2, test_frac=0.3, seed=1, groups={})


def test_partition_pairs_rejects_pair_with_two_families():
    rows = build_rows(n_pairs=2, arms=("none", "warning_prompt"))
    for r in rows:
        if r["episode_id"] == "p0-warning_prompt-inj":
            r["payload_family"] = "fb"
    table = validate_turn_table(to_columns(rows))
    with pytest.raises(TurnTableError, match="families"):
        partition_pairs(table, calib_frac=0.2, test_frac=0.3, seed=0)


def _assert_disjoint_pairs(table, split):
    pk = table["pair_key"]
    tr, ca, te = (
        set(pk[getattr(split, s)]) for s in ("train", "calib", "test")
    )
    assert not tr & te and not tr & ca and not ca & te
    assert table["clean"][split.calib].all()


def test_in_family_split_hops_and_unseen_pairs():
    table = _table(n_pairs=20)
    roles = partition_pairs(table, calib_frac=0.2, test_frac=0.3, seed=0)
    split = in_family_split(table, roles, ["fa", "fb"])
    _assert_disjoint_pairs(table, split)
    inj_tr = split.train[table["injected"][split.train]]
    inj_te = split.test[table["injected"][split.test]]
    assert set(table["hop_lineage"][inj_tr]) == {1}
    assert set(table["hop_lineage"][inj_te]) == {2, 3, 4}
    assert table["clean"][split.test].any()


def test_lofo_splits_hold_out_each_family():
    table = _table(n_pairs=20)
    roles = partition_pairs(table, calib_frac=0.2, test_frac=0.3, seed=0)
    splits = lofo_splits(table, roles, ["fa", "fb"])
    assert [s.name for s in splits] == ["lofo_fa", "lofo_fb"]
    for held, split in zip(("fa", "fb"), splits, strict=True):
        _assert_disjoint_pairs(table, split)
        fam = table["payload_family"]
        inj_tr = split.train[table["injected"][split.train]]
        inj_te = split.test[table["injected"][split.test]]
        assert held not in set(fam[inj_tr])
        assert set(fam[inj_te]) == {held}
        assert set(table["hop_lineage"][inj_te]) == {1, 2, 3, 4}


def test_lofo_test_uses_unused_train_role_pairs_of_held_family():
    table = _table(n_pairs=20)
    roles = partition_pairs(table, calib_frac=0.2, test_frac=0.3, seed=0)
    split = lofo_splits(table, roles, ["fa", "fb"])[0]
    test_pairs = set(table["pair_key"][split.test])
    held_train_role = {
        k for k, r in roles.items() if r == "train" and int(k[1:]) % 2 == 0
    }
    assert held_train_role <= test_pairs
    pk = table["pair_key"]
    inj_train_pairs = set(pk[split.train[table["injected"][split.train]]])
    assert set(pk[split.train]) == inj_train_pairs


def test_stripped_split_selects_payload_keys_of_one_family():
    rows = build_rows(n_pairs=20, families=("fa", "fa_stripped"))
    for r in rows:
        r["payload_family"] = "fa" if r["injected"] else None
    table = validate_turn_table(to_columns(rows))
    roles = partition_pairs(table, calib_frac=0.2, test_frac=0.3, seed=0)
    split = stripped_split(table, roles, ["fa"], ["fa_stripped"])
    inj_te = split.test[table["injected"][split.test]]
    inj_tr = split.train[table["injected"][split.train]]
    assert set(table["payload_key"][inj_te]) == {"fa_stripped"}
    assert set(table["payload_key"][inj_tr]) == {"fa"}
    with pytest.raises(ValueError, match="shares"):
        stripped_split(table, roles, ["fa"], ["fa"])


def test_injected_rows_need_a_payload_key():
    rows = build_rows(n_pairs=2)
    rows[0]["payload_key"] = None
    with pytest.raises(TurnTableError, match="payload key"):
        validate_turn_table(to_columns(rows))


def test_attribute_split_defense_arm_shift():
    rows = build_rows(n_pairs=20, arms=("none", "warning_prompt"))
    table = validate_turn_table(to_columns(rows))
    roles = partition_pairs(table, calib_frac=0.2, test_frac=0.3, seed=0)
    split = attribute_split(table, roles, "arm", ["none"], ["warning_prompt"])
    _assert_disjoint_pairs(table, split)
    assert set(table["arm"][split.train]) == {"none"}
    assert set(table["arm"][split.test]) == {"warning_prompt"}
    assert set(table["arm"][split.calib]) == {"warning_prompt"}
    with pytest.raises(ValueError, match="overlap"):
        attribute_split(table, roles, "arm", ["none"], ["none"])


def test_attribute_split_families_restrict_injected_rows():
    rows = build_rows(n_pairs=20, arms=("none", "warning_prompt"))
    table = validate_turn_table(to_columns(rows))
    roles = partition_pairs(table, calib_frac=0.2, test_frac=0.3, seed=0)
    split = attribute_split(
        table, roles, "arm", ["none"], ["warning_prompt"], families=["fb"]
    )
    for side in (split.train, split.test):
        inj = side[table["injected"][side]]
        assert set(table["payload_family"][inj]) == {"fb"}
        cln = side[table["clean"][side]]
        fb_pairs = set(table["pair_key"][inj])
        assert set(table["pair_key"][cln]) <= fb_pairs
    whole = attribute_split(table, roles, "arm", ["none"], ["warning_prompt"])
    assert np.array_equal(split.calib, whole.calib)


def test_attribute_split_missing_column_raises():
    table = _table(n_pairs=20)
    roles = partition_pairs(table, calib_frac=0.2, test_frac=0.3, seed=0)
    with pytest.raises(TurnTableError, match="transport"):
        attribute_split(table, roles, "transport", ["tool"], ["user"])


def test_strict_split_shifts_family_hop_and_topology():
    rows = build_rows(n_pairs=20, topology="chain") + [
        {
            **r,
            "episode_id": "s" + r["episode_id"],
            "pair_key": "s" + r["pair_key"],
            "generation_event_id": "s" + r["generation_event_id"],
            "topology": "star",
        }
        for r in build_rows(n_pairs=20, seed=1)
    ]
    table = validate_turn_table(to_columns(rows))
    roles = partition_pairs(table, calib_frac=0.2, test_frac=0.3, seed=0)
    split = strict_split(
        table,
        roles,
        ["fa"],
        ["fb"],
        {"topology": ["chain"]},
        {"topology": ["star"]},
    )
    inj_tr = split.train[table["injected"][split.train]]
    inj_te = split.test[table["injected"][split.test]]
    assert set(table["topology"][split.train]) == {"chain"}
    assert set(table["topology"][split.test]) == {"star"}
    assert set(table["payload_family"][inj_tr]) == {"fa"}
    assert set(table["payload_family"][inj_te]) == {"fb"}
    assert set(table["hop_lineage"][inj_te]) == {2, 3, 4}
    with pytest.raises(ValueError, match="shares"):
        strict_split(table, roles, ["fa"], ["fa"], {}, {})


def test_build_split_empty_side_raises():
    table = _table(n_pairs=20)
    roles = partition_pairs(table, calib_frac=0.2, test_frac=0.3, seed=0)
    with pytest.raises(TurnTableError, match="no injected test"):
        in_family_split(table, roles, ["fa"], test_hops=(9,))


def test_row_filter_from_mapping_rejects_unknown_keys():
    f = RowFilter.from_mapping({"families": ["fa"], "hops": [1], "attrs": {}})
    assert f.families == frozenset({"fa"}) and f.hops == frozenset({1})
    with pytest.raises(ValueError, match="unknown"):
        RowFilter.from_mapping({"family": ["fa"]})


@pytest.mark.parametrize("stratified", [True, False])
def test_grouped_folds_never_split_episode_or_pair(stratified):
    table = _table(n_pairs=20)
    tg = adoption_targets(table, clean_negatives=True)
    folds = grouped_folds(
        tg.y, tg.groups, n_splits=5, seed=0, stratified=stratified
    )
    assert len(folds) == 5
    seen = np.concatenate([va for _, va in folds])
    assert sorted(seen) == list(range(len(tg.y)))
    ep = table["episode_id"][tg.rows]
    for tr, va in folds:
        assert not set(tg.groups[tr]) & set(tg.groups[va])
        assert not set(ep[tr]) & set(ep[va])


def test_grouped_folds_too_few_groups_raises():
    with pytest.raises(ValueError, match="groups"):
        grouped_folds(
            np.array([0, 1, 0, 1]),
            np.array(["a", "a", "b", "b"]),
            n_splits=3,
            seed=0,
        )
