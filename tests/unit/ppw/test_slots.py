from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from senior_design_ai_safety.ppw import slots
from senior_design_ai_safety.ppw.keys import derive_keyring, kdf
from senior_design_ai_safety.ppw.params import PPWParams
from senior_design_ai_safety.ppw.prf import ctx_seed

MASTER = bytes(range(32))
KEYS = derive_keyring(kdf(MASTER, b"A"), MASTER)
P = PPWParams()


def _distinct_contexts(n: int) -> np.ndarray:
    rng = np.random.default_rng(20)
    toks = rng.choice(2**31, size=n + 1, replace=False)
    return toks


def test_plan_slots_repeats_and_prefix_skipped() -> None:
    plan = slots.plan_slots([5, 6, 5, 6, 5, 6], KEYS, P)
    assert plan.pos.tolist() == [2, 3]
    assert plan.ctx.tolist() == [[5, 6], [6, 5]]


@pytest.mark.parametrize("tokens", [[], [7], [7, 8]])
def test_plan_slots_short_message_is_empty(tokens: list[int]) -> None:
    plan = slots.plan_slots(tokens, KEYS, P)
    assert plan.pos.size == 0 and plan.ctx.shape == (0, 2)


def test_plan_slots_special_ids_excluded_but_marked_seen() -> None:
    seen: set[tuple[int, ...]] = set()
    plan = slots.plan_slots(
        [7, 8, 99, 1, 7, 8, 3], KEYS, P, seen, special_ids=frozenset({99})
    )
    assert plan.pos.tolist() == [5]
    assert seen == {(7, 8), (8, 99), (99, 1), (1, 7)}


def test_plan_slots_shared_seen_spans_messages() -> None:
    seen: set[tuple[int, ...]] = set()
    first = slots.plan_slots([1, 2, 3, 4], KEYS, P, seen)
    second = slots.plan_slots([9, 2, 3, 4, 5], KEYS, P, seen)
    assert first.pos.tolist() == [2, 3]
    assert second.pos.tolist() == [2, 4]


def test_plan_slots_h1_variant_uses_single_token_context() -> None:
    plan = slots.plan_slots([4, 4, 5, 4], KEYS, PPWParams(h=1))
    assert plan.pos.tolist() == [1, 3]
    assert plan.ctx.shape == (2, 1)


def test_plan_slots_layers_and_chunks_consistent() -> None:
    toks = _distinct_contexts(3000)
    plan = slots.plan_slots(toks, KEYS, P)
    assert plan.pos.tolist() == list(range(2, 3001))
    for i in range(0, plan.pos.size, 97):
        ctx = tuple(plan.ctx[i].tolist())
        assert plan.layer[i] == slots.layer_of(KEYS.K_L, ctx, P.shares)
        want = slots.chunk_of(KEYS.K_P_chunk, ctx, 3)
        assert plan.chunk[i] == (want if plan.layer[i] == "P" else -1)
    assert np.all((plan.chunk >= 0) == (plan.layer == "P"))
    for arr in (plan.pos, plan.ctx, plan.layer, plan.chunk):
        assert not arr.flags.writeable


@pytest.mark.parametrize("shares", [(0.25, 0.25, 0.50), (0.20, 0.20, 0.60)])
def test_layer_shares_match_targets(shares: tuple[float, float, float]) -> None:
    p = PPWParams(shares=shares)
    plan = slots.plan_slots(_distinct_contexts(20_000), KEYS, p)
    freq = [np.mean(plan.layer == ell) for ell in slots.LAYERS]
    assert np.allclose(freq, shares, atol=0.015)
    chunk_freq = np.bincount(plan.chunk[plan.chunk >= 0], minlength=3) / max(
        1, int((plan.chunk >= 0).sum())
    )
    assert np.allclose(chunk_freq, 1 / 3, atol=0.02)


@pytest.mark.parametrize(
    ("shares", "layer"),
    [((1, 0, 0), "A"), ((0, 1, 0), "O"), ((0, 0, 1), "P")],
)
def test_layer_of_degenerate_shares(shares: tuple, layer: str) -> None:
    for ctx in [(0, 0), (1, 2), (2**32 - 1, 7)]:
        assert slots.layer_of(KEYS.K_L, ctx, shares) == layer


def test_layer_of_compares_l_seed_to_thresholds() -> None:
    t_a, t_o = P.layer_thresholds
    for ctx in [(i, i + 1) for i in range(200)]:
        z = ctx_seed(KEYS.K_L, "L", ctx)
        want = "A" if z < t_a else ("O" if z < t_o else "P")
        assert slots.layer_of(KEYS.K_L, ctx, P.shares) == want


def test_chunk_key_changes_chunks_not_layers() -> None:
    other = dataclasses.replace(KEYS, K_P_chunk=kdf(MASTER, b"other"))
    toks = _distinct_contexts(600)
    a, b = slots.plan_slots(toks, KEYS, P), slots.plan_slots(toks, other, P)
    assert np.array_equal(a.layer, b.layer)
    assert not np.array_equal(a.chunk, b.chunk)


def test_chunk_of_is_seed_mod_k() -> None:
    ctx = (1000, 2000)
    assert slots.chunk_of(KEYS.K_P_chunk, ctx, 4) == (
        ctx_seed(KEYS.K_P_chunk, "C", ctx) % 4
    )
    with pytest.raises(ValueError):
        slots.chunk_of(KEYS.K_P_chunk, ctx, 0)


def test_eta_chunk_encoding() -> None:
    assert slots.eta_chunk(2, 0xBEEF) == (2 << 32) | 0xBEEF
    vals = slots.eta_chunk(1, np.arange(4))
    assert vals.dtype == np.uint64
    assert vals.tolist() == [(1 << 32) | v for v in range(4)]
    with pytest.raises(ValueError):
        slots.eta_chunk(0, 2**32)
    with pytest.raises(ValueError):
        slots.eta_chunk(-1, 0)


def test_plan_slots_deterministic() -> None:
    toks = _distinct_contexts(500)
    a, b = slots.plan_slots(toks, KEYS, P), slots.plan_slots(toks, KEYS, P)
    for name in ("pos", "ctx", "layer", "chunk"):
        assert np.array_equal(getattr(a, name), getattr(b, name))


@pytest.mark.parametrize(
    "tokens", [[1, -2, 3], [1, 2**32, 3], np.zeros((2, 3), dtype=np.int64)]
)
def test_plan_slots_invalid_tokens_raise(tokens: object) -> None:
    with pytest.raises(ValueError):
        slots.plan_slots(tokens, KEYS, P)
