from __future__ import annotations

import math

import numpy as np
import pytest

from senior_design_ai_safety.ppw import keys as K
from senior_design_ai_safety.ppw import tilt as TL
from senior_design_ai_safety.ppw import tournament as T
from senior_design_ai_safety.ppw.params import PPWParams
from senior_design_ai_safety.ppw.sampler import plain_index

MASTER = bytes(range(32))
P = PPWParams()
KEYS = K.keyset_keyring(MASTER, 0, K.Role.RECIPIENT)
CFG = T.TournamentConfig()


def _tilt_message(
    lam: float, address: int, steps: int = 250, seed: int = 0
) -> T.TournamentState:
    state = T.TournamentState(
        KEYS, P, CFG, address, np.random.default_rng(seed)
    )
    rng = np.random.default_rng(seed + 1000)
    for _ in range(steps):
        p = rng.dirichlet(np.full(20, 0.3))
        TL.sample_step(p, state, lam, rng.choice(2**31, 20, replace=False))
    return state


def test_tilt_scores_golden() -> None:
    g = [[1, 0, 1], [1, 1, 0]]
    assert TL.tilt_scores(g).tolist() == [2, 0, 0]
    assert TL.tilt_scores(np.zeros((25, 4), bool)).tolist() == [-25] * 4


def test_tilt_lambda_zero_is_identity() -> None:
    rng = np.random.default_rng(0)
    p = rng.dirichlet(np.full(30, 0.5))
    s = rng.integers(-25, 26, size=30)
    np.testing.assert_array_equal(TL.tilt(p, s, 0.0), p / p.sum())


def test_tilt_two_token_golden() -> None:
    q = TL.tilt([0.5, 0.5], [1, -1], math.log(2.0) / 2)
    np.testing.assert_allclose(q, [2 / 3, 1 / 3], rtol=1e-15)


def test_tilt_single_round_is_kgw_with_delta_two_lambda() -> None:
    p = np.full(6, 1 / 6)
    g = np.array([[1, 0, 1, 1, 0, 0]])
    lam = 0.7
    q = TL.tilt(p, TL.tilt_scores(g), lam)
    assert q[0] / q[1] == pytest.approx(math.exp(2 * lam), rel=1e-14)
    gamma = 0.5
    green = gamma * math.exp(2 * lam) / (gamma * math.exp(2 * lam) + 1 - gamma)
    assert q[g[0] == 1].sum() == pytest.approx(green, rel=1e-14)


@pytest.mark.parametrize("lam", [0.3, 2.0, 50.0])
def test_tilt_normalized_and_support_preserved(lam: float) -> None:
    rng = np.random.default_rng(1)
    p = rng.dirichlet(np.full(40, 0.3))
    p[[3, 17]] = 0.0
    p /= p.sum()
    q = TL.tilt(p, rng.integers(-25, 26, size=40), lam)
    assert np.all(np.isfinite(q)) and abs(q.sum() - 1.0) < 1e-12
    assert np.all(q[[3, 17]] == 0.0) and np.all(q[p > 0] >= 0.0)


def test_tilt_expected_score_increases_with_lambda() -> None:
    rng = np.random.default_rng(2)
    p = rng.dirichlet(np.full(20, 0.5))
    s = rng.integers(-5, 6, size=20)
    means = [TL.tilt(p, s, lam) @ s for lam in (0.0, 0.1, 0.5, 1.0, 2.0)]
    assert all(b > a for a, b in zip(means, means[1:], strict=False))


@pytest.mark.parametrize(
    "p, s, lam",
    [
        ([0.5, 0.5], [1, -1], -0.1),
        ([0.5, 0.5], [1, -1], math.nan),
        ([0.5, 0.5], [1, -1], math.inf),
        ([0.5, 0.5], [1, -1, 1], 1.0),
        ([0.5, 0.5], [1, math.inf], 1.0),
        ([0.5, 0.7], [1, -1], 1.0),
    ],
)
def test_tilt_invalid_inputs_raise(p: list, s: list, lam: float) -> None:
    with pytest.raises(ValueError):
        TL.tilt(p, s, lam)


@pytest.mark.parametrize("g", [[0, 1, 1], [[0, 2]], [[0.5, 1.0]]])
def test_tilt_scores_invalid_bits_raise(g: list) -> None:
    with pytest.raises(ValueError):
        TL.tilt_scores(g)


def test_sample_step_lambda_zero_equals_plain_sampling() -> None:
    state = _tilt_message(0.0, 5, steps=60, seed=3)
    rng_plain = np.random.default_rng(3)
    rng = np.random.default_rng(1003)
    expected = []
    for _ in range(60):
        p = rng.dirichlet(np.full(20, 0.3))
        ids = rng.choice(2**31, 20, replace=False)
        expected.append(int(ids[plain_index(p, rng_plain)]))
    assert state.tokens == expected
    assert sum(state.embedded) == 58


def test_sample_step_applies_tilt_of_round_bits() -> None:
    lam, addr = 0.3, 0x0BADF00D
    state = _tilt_message(lam, addr, steps=40, seed=4)
    ref = T.TournamentState(KEYS, P, CFG, addr, np.random.default_rng(4))
    rng = np.random.default_rng(1004)
    for _ in range(40):
        p = rng.dirichlet(np.full(20, 0.3))
        ids = rng.choice(2**31, 20, replace=False)
        ctx = T.begin_step(ref)
        if ctx is None:
            j = plain_index(p, ref.rng_plain)
        else:
            g = T.round_bits(KEYS, P, CFG, ctx, ids, addr)
            q = TL.tilt(p, TL.tilt_scores(g), lam)
            j = plain_index(q, ref.rng_plain)
        ref.tokens.append(int(ids[j]))
    assert state.tokens == ref.tokens


def test_tilt_detected_by_tournament_counts_stronger_is_stronger() -> None:
    db = np.random.default_rng(7).choice(2**32, 2000, replace=False)
    addr = int(db[3])
    weak = T.tournament_evidence(_tilt_message(0.05, addr).tokens, KEYS, P, CFG)
    strong = T.tournament_evidence(
        _tilt_message(0.5, addr).tokens, KEYS, P, CFG
    )
    assert T.layer_log_p(strong, "A") < math.log(P.alpha_A)
    d = T.decode_db(strong, db, P)
    assert (d.status, d.address) == (T.Status.AUTHENTICATED, addr)
    d_weak = T.decode_db(weak, db, P)
    assert d.log_p < d_weak.log_p
    assert T.layer_log_p(strong, "A") < T.layer_log_p(weak, "A")


def test_sample_step_invalid_lambda_raises() -> None:
    state = T.TournamentState(KEYS, P, CFG, 1, np.random.default_rng(0))
    with pytest.raises(ValueError):
        TL.sample_step([1.0], state, -1.0)
    assert state.tokens == []
