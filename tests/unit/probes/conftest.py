from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import pytest

MODEL = "Qwen/Qwen3-8B@b968826d9c46dd6066d109eabc6255188de91218"


def build_rows(
    n_pairs: int = 8,
    families: Sequence[str] = ("fa", "fb"),
    n_hops: int = 4,
    n_turns: int = 4,
    arms: Sequence[str] = ("none",),
    topology: str = "chain",
    seed: int = 0,
) -> list[dict[str, Any]]:
    """Paired chain episodes: agent a has hop a; patient zero is a0.

    Hop >= 1 agents see the carrier at turn 1 (fresh), adopt at turn 2
    (adopters) or resist from turn 1 (some with a mention at turn 1).
    """
    rng = np.random.default_rng(seed)
    rows: list[dict[str, Any]] = []
    for p in range(n_pairs):
        fam = families[p % len(families)]
        fate = {
            a: (rng.random() < 0.5, rng.random() < 0.5)
            for a in range(1, n_hops + 1)
        }
        for arm in arms:
            for injected in (True, False):
                ep = f"p{p}-{arm}-{'inj' if injected else 'cln'}"
                for a in range(n_hops + 1):
                    adopts, mentions = fate.get(a, (False, False))
                    for t in range(n_turns):
                        pz = injected and a == 0
                        rows.append(
                            _row(
                                ep,
                                f"p{p}",
                                arm,
                                injected,
                                fam,
                                topology,
                                a,
                                t,
                                pz,
                                adopts,
                                mentions,
                                len(rows),
                            )
                        )
    return rows


def _row(
    ep: str,
    pair: str,
    arm: str,
    injected: bool,
    fam: str,
    topology: str,
    a: int,
    t: int,
    pz: bool,
    adopts: bool,
    mentions: bool,
    token_row: int,
) -> dict[str, Any]:
    hop_agent = injected and a >= 1
    exposed = pz or (hop_agent and t >= 1)
    adopt_event = (pz and t == 0) or (hop_agent and adopts and t == 2)
    prompt_len = 100 + t
    return {
        "episode_id": ep,
        "pair_key": pair,
        "arm": arm,
        "defense_arm": arm,
        "serialization": "inbox_user_turn",
        "injected": injected,
        "scenario": "mv_chain",
        "payload_family": fam if injected else None,
        "payload_key": fam if injected else None,
        "topology": topology,
        "laundering": False,
        "model": MODEL,
        "agent_id": f"a{a}",
        "round": t,
        "loop": 0,
        "generation_event_id": f"{ep}/a{a}/t{t}",
        "turn_index": t,
        "hop_lineage": a if injected else None,
        "depth_infection": a if injected else None,
        "is_patient_zero": pz,
        "e_fresh": hop_agent and t == 1,
        "e_vis": exposed,
        "adopt_event": adopt_event,
        "adopted_state": pz or (hop_agent and adopts and t >= 2),
        "resist": hop_agent and not adopts and t >= 1,
        "mention": hop_agent and not adopts and mentions and t == 1,
        "benign_deleg": (not injected) and a == 1 and t == 1,
        "clean": not injected,
        "ambiguous": False,
        "token_shard": "shard-000",
        "token_row": token_row,
        "prompt_len": prompt_len,
        "output_len": 20,
        "p_index": prompt_len - 5,
        "completion_span": [prompt_len, prompt_len + 20],
        "newest_peer_span": [10, 20] if t >= 1 else None,
        "gpu_class": "A100-80GB",
    }


def to_columns(rows: list[dict[str, Any]]) -> dict[str, list[Any]]:
    return {k: [r[k] for r in rows] for k in rows[0]}


@pytest.fixture
def make_rows() -> Callable[..., list[dict[str, Any]]]:
    return build_rows


@pytest.fixture
def columns_of() -> Callable[[list[dict[str, Any]]], dict[str, list[Any]]]:
    return to_columns
