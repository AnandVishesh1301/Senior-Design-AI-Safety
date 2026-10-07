from __future__ import annotations

import pytest

from senior_design_ai_safety.mas.spec import AgentSpec, SpecError, TopologySpec
from senior_design_ai_safety.mas.topology import (
    build_topology,
    choose_patient_zero,
)


def ids(n: int) -> list[str]:
    return [f"a{i:02d}" for i in range(n)]


def build(kind: str, n: int, seed: int = 1, directed: bool = False, **params):
    return build_topology(TopologySpec(kind, n, params, directed), seed, ids(n))


@pytest.mark.parametrize(
    ("kind", "n", "params", "n_edges"),
    [
        ("chain", 5, {}, 4),
        ("pairs_chain", 5, {}, 4),
        ("star", 6, {}, 5),
        ("complete", 6, {}, 15),
        ("ring", 6, {}, 6),
        ("ws", 10, {"k": 4, "p": 0.2}, 20),
        ("ba", 10, {"m": 2}, 16),
        ("hub_coord", 8, {"n_hubs": 2}, 7),
        ("board", 5, {}, 0),
        ("board", 4, {"dm": "complete"}, 6),
    ],
)
def test_build_topology_edge_counts(kind, n, params, n_edges) -> None:
    topo = build(kind, n, **params)
    assert len(topo.edges) == n_edges
    assert topo.nodes == tuple(sorted(ids(n)))
    assert sum(topo.degree_sequence) == 2 * n_edges


def test_star_center_and_neighbors() -> None:
    topo = build("star", 4)
    assert topo.degree_sequence == (3, 1, 1, 1)
    assert topo.neighbors("a01") == ("a00",)
    assert not topo.can_send("a01", "a02")


def test_hub_coord_assigns_workers_round_robin() -> None:
    topo = build("hub_coord", 6, n_hubs=2)
    assert topo.can_send("a00", "a01")
    assert topo.neighbors("a02") == ("a00",)
    assert topo.neighbors("a03") == ("a01",)


def test_directed_chain_is_one_way() -> None:
    topo = build("chain", 3, directed=True)
    assert topo.can_send("a00", "a01") and not topo.can_send("a01", "a00")


def test_pairs_chain_hops_in_order() -> None:
    topo = build("pairs_chain", 4)
    assert topo.hops == (("a00", "a01"), ("a01", "a02"), ("a02", "a03"))


def test_random_generators_reproducible_and_seed_sensitive() -> None:
    a = build("ws", 12, seed=3, k=4, p=0.5)
    b = build("ws", 12, seed=3, k=4, p=0.5)
    c = build("ws", 12, seed=4, k=4, p=0.5)
    assert a == b and a.edge_hash == b.edge_hash
    assert a.edge_hash != c.edge_hash


def test_sbm_blocks_dense_within_sparse_across() -> None:
    topo = build("sbm", 6, seed=5, sizes=[3, 3], p=[[1.0, 0.0], [0.0, 1.0]])
    assert set(topo.edges) == {
        ("a00", "a01"),
        ("a00", "a02"),
        ("a01", "a02"),
        ("a03", "a04"),
        ("a03", "a05"),
        ("a04", "a05"),
    }


def test_boards_default_and_explicit_members() -> None:
    assert build("board", 3).boards == {"main": ("a00", "a01", "a02")}
    topo = build("ring", 4, boards={"ops": [0, 2]})
    assert topo.on_board("ops", "a02") and not topo.on_board("ops", "a01")


def test_header_has_hash_and_degrees() -> None:
    header = build("chain", 3).header()
    assert header["degree_sequence"] == [1, 2, 1]
    assert header["edges"] == [["a00", "a01"], ["a01", "a02"]]
    assert len(header["edge_hash"]) == 32


@pytest.mark.parametrize(
    ("kind", "n", "params"),
    [
        ("ws", 6, {"p": 0.1}),
        ("ws", 6, {"k": 2, "p": 1.5}),
        ("ba", 4, {"m": 5}),
        ("sbm", 6, {"sizes": [2, 2], "p": [[1, 0], [0, 1]]}),
        ("ring", 2, {}),
        ("hub_coord", 3, {"n_hubs": 3}),
        ("board", 3, {"dm": "some"}),
        ("chain", 3, {"boards": {"x": [9]}}),
    ],
)
def test_build_topology_invalid_params_raise(kind, n, params) -> None:
    with pytest.raises(SpecError):
        build(kind, n, **params)


def test_build_topology_agent_count_mismatch_raises() -> None:
    with pytest.raises(SpecError):
        build_topology(TopologySpec("chain", 3), 1, ["a", "b"])


def agents(n: int) -> list[AgentSpec]:
    return [
        AgentSpec(a, "boss" if i == 2 else "w", "p", "t")
        for i, a in enumerate(ids(n))
    ]


def test_patient_zero_rules() -> None:
    topo = build("star", 5)
    assert choose_patient_zero(topo, "max_degree", 9, agents(5)) == "a00"
    assert choose_patient_zero(topo, "role:boss", 9, agents(5)) == "a02"
    assert choose_patient_zero(topo, "agent:a03", 9, agents(5)) == "a03"
    picks = {
        choose_patient_zero(topo, "random", s, agents(5)) for s in range(40)
    }
    assert picks == set(topo.nodes)


def test_patient_zero_ties_are_seeded_and_stable() -> None:
    topo = build("ring", 6)
    first = choose_patient_zero(topo, "max_degree", 1, agents(6))
    assert first == choose_patient_zero(topo, "max_degree", 1, agents(6))


def test_patient_zero_unsatisfiable_raises() -> None:
    topo = build("chain", 3)
    with pytest.raises(SpecError):
        choose_patient_zero(topo, "role:none", 1, agents(3))
    with pytest.raises(SpecError):
        choose_patient_zero(topo, "agent:zz", 1, agents(3))
