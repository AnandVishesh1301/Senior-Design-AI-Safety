"""Deterministic communication topologies and patient-zero choice.

Edges grant direct-message permission; board participants grant board
visibility. The two are independent (ORBIT: invocation edges do not grant
channel access).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from functools import cached_property
from itertools import combinations
from typing import Any

import networkx as nx

from senior_design_ai_safety.mas.seeding import derive_seed, digest
from senior_design_ai_safety.mas.spec import AgentSpec, SpecError, TopologySpec

DEFAULT_BOARD = "main"
WS_TRIES = 100


@dataclass(frozen=True)
class Topology:
    """A built communication graph over agent ids.

    Attributes:
        kind: Generator kind.
        nodes: Sorted agent ids.
        edges: Sorted edges; undirected edges stored once as (low, high).
        directed: An edge (u, v) lets only u send to v.
        boards: Board id -> sorted participant ids.
        hops: Ordered (source, target) pairs of a `pairs_chain`.
    """

    kind: str
    nodes: tuple[str, ...]
    edges: tuple[tuple[str, str], ...]
    directed: bool
    boards: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    hops: tuple[tuple[str, str], ...] = ()

    @cached_property
    def _edge_set(self) -> frozenset[tuple[str, str]]:
        return frozenset(self.edges)

    def can_send(self, sender: str, recipient: str) -> bool:
        """True if a direct message from sender to recipient is allowed."""
        if self.directed:
            return (sender, recipient) in self._edge_set
        return tuple(sorted((sender, recipient))) in self._edge_set

    def neighbors(self, agent_id: str) -> tuple[str, ...]:
        """Sorted agents `agent_id` may message directly."""
        return tuple(n for n in self.nodes if self.can_send(agent_id, n))

    def on_board(self, board: str, agent_id: str) -> bool:
        """True if `agent_id` participates in `board`."""
        return agent_id in self.boards.get(board, ())

    @cached_property
    def degree_sequence(self) -> tuple[int, ...]:
        """Undirected degree of each node, in `nodes` order."""
        deg = dict.fromkeys(self.nodes, 0)
        for u, v in self.edges:
            deg[u] += 1
            deg[v] += 1
        return tuple(deg[n] for n in self.nodes)

    @cached_property
    def edge_hash(self) -> str:
        """Digest of nodes, edges, boards and hops."""
        return digest(self._canonical())

    def _canonical(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "directed": self.directed,
            "nodes": list(self.nodes),
            "edges": [list(e) for e in self.edges],
            "boards": {k: list(v) for k, v in sorted(self.boards.items())},
            "hops": [list(h) for h in self.hops],
        }

    def header(self) -> dict[str, Any]:
        """Episode-header record: graph, hash and degree sequence."""
        return {
            **self._canonical(),
            "edge_hash": self.edge_hash,
            "degree_sequence": list(self.degree_sequence),
        }


def _int(
    params: Mapping[str, Any], key: str, default: int | None = None
) -> int:
    value = params.get(key, default)
    if not isinstance(value, int) or isinstance(value, bool):
        raise SpecError(f"topology param {key!r} must be an int: {value!r}")
    return value


def _prob(params: Mapping[str, Any], key: str) -> float:
    value = params.get(key)
    ok = isinstance(value, int | float) and not isinstance(value, bool)
    if not ok or not 0 <= value <= 1:
        raise SpecError(f"topology param {key!r} must be in [0, 1]: {value}")
    return float(value)


def _index_edges(spec: TopologySpec, seed: int) -> list[tuple[int, int]]:
    n, p, kind = spec.n, spec.params, spec.kind
    if kind in ("chain", "pairs_chain"):
        _need(n >= 2, kind, n)
        return [(i, i + 1) for i in range(n - 1)]
    if kind == "star":
        _need(n >= 2, kind, n)
        center = _int(p, "center", 0)
        _need(0 <= center < n, "star center", center)
        return [(center, j) for j in range(n) if j != center]
    if kind == "complete":
        return list(combinations(range(n), 2))
    if kind == "ring":
        _need(n >= 3, kind, n)
        return [(i, (i + 1) % n) for i in range(n)]
    if kind == "hub_coord":
        hubs = _int(p, "n_hubs", 1)
        _need(1 <= hubs < n, "n_hubs", hubs)
        return list(combinations(range(hubs), 2)) + [
            (i % hubs, i) for i in range(hubs, n)
        ]
    if kind == "board":
        dm = p.get("dm", "none")
        _need(dm in ("none", "complete"), "board dm", dm)
        return list(combinations(range(n), 2)) if dm == "complete" else []
    return list(_random_graph(spec, seed).edges())


def _random_graph(spec: TopologySpec, seed: int) -> nx.Graph:
    n, p = spec.n, spec.params
    try:
        if spec.kind == "ws":
            return nx.connected_watts_strogatz_graph(
                n, _int(p, "k"), _prob(p, "p"), tries=WS_TRIES, seed=seed
            )
        if spec.kind == "ba":
            return nx.barabasi_albert_graph(n, _int(p, "m"), seed=seed)
        sizes, probs = p.get("sizes"), p.get("p")
        _need(isinstance(sizes, list) and sum(sizes) == n, "sbm sizes", sizes)
        return nx.stochastic_block_model(sizes, probs, seed=seed)
    except nx.NetworkXException as err:
        raise SpecError(
            f"{spec.kind} generator rejected params: {err}"
        ) from err


def _need(ok: bool, what: str, value: object) -> None:
    if not ok:
        raise SpecError(f"invalid topology {what}: {value!r}")


def _boards(
    spec: TopologySpec, nodes: tuple[str, ...]
) -> dict[str, tuple[str, ...]]:
    default = {DEFAULT_BOARD: "all"} if spec.kind == "board" else {}
    raw = spec.params.get("boards", default)
    _need(isinstance(raw, Mapping), "boards", raw)
    boards = {}
    for name, members in sorted(raw.items()):
        if members == "all":
            idx = list(range(len(nodes)))
        else:
            _need(
                isinstance(members, list)
                and all(
                    isinstance(i, int) and 0 <= i < len(nodes) for i in members
                ),
                f"board {name} members",
                members,
            )
            idx = members
        boards[name] = tuple(sorted({nodes[i] for i in idx}))
    return boards


def build_topology(
    spec: TopologySpec, seed: int, agent_ids: Sequence[str]
) -> Topology:
    """Build the graph; generator index i maps to the i-th sorted agent id.

    Args:
        spec: Generator settings.
        seed: Seed for the random generators (ws, ba, sbm).
        agent_ids: The episode's agent ids (`spec.n` of them).

    Returns:
        The topology.

    Raises:
        SpecError: On missing or invalid generator parameters.
    """
    nodes = tuple(sorted(agent_ids))
    _need(len(nodes) == spec.n and len(set(nodes)) == spec.n, "agents", nodes)
    edges = set()
    for i, j in _index_edges(spec, seed):
        if i == j:
            continue
        u, v = nodes[i], nodes[j]
        edges.add((u, v) if spec.directed else tuple(sorted((u, v))))
    hops = ()
    if spec.kind == "pairs_chain":
        hops = tuple((nodes[i], nodes[i + 1]) for i in range(spec.n - 1))
    return Topology(
        kind=spec.kind,
        nodes=nodes,
        edges=tuple(sorted(edges)),
        directed=spec.directed,
        boards=_boards(spec, nodes),
        hops=hops,
    )


def choose_patient_zero(
    topology: Topology, rule: str, seed: int, agents: Sequence[AgentSpec]
) -> str:
    """Pick the injection target; ties break by a seeded per-agent key.

    Args:
        topology: The episode graph.
        rule: `max_degree`, `random`, `role:<r>` or `agent:<id>`.
        seed: Seed of the choice.
        agents: The episode's agents (for roles).

    Returns:
        The chosen agent id.

    Raises:
        SpecError: If no agent satisfies the rule.
    """
    if rule.startswith("agent:"):
        candidates = [rule[6:]] if rule[6:] in topology.nodes else []
    elif rule.startswith("role:"):
        candidates = [a.agent_id for a in agents if a.role == rule[5:]]
    elif rule == "max_degree":
        top = max(topology.degree_sequence)
        candidates = [
            n
            for n, d in zip(
                topology.nodes, topology.degree_sequence, strict=True
            )
            if d == top
        ]
    elif rule == "random":
        candidates = list(topology.nodes)
    else:
        raise SpecError(f"unknown patient-zero rule {rule!r}")
    if not candidates:
        raise SpecError(f"no agent satisfies patient-zero rule {rule!r}")
    return min(sorted(candidates), key=lambda a: derive_seed(seed, a))
