from __future__ import annotations

import itertools
import math

import numpy as np
import pytest
from scipy.special import gammaincc

from senior_design_ai_safety.ppw import stats

LOG_1E2 = math.log(1e-2)


def _lr_objective(lam: float, z: float, a: np.ndarray) -> float:
    return lam * z + float(stats.lr_log_mgf(lam, a).sum())


def _match_objective(lam: float, s: float, pi: np.ndarray, w: np.ndarray):
    return -lam * s + float(np.log1p(-pi + pi * np.exp(lam * w)).sum())


# --- text-only Gamma tail (spec §14 items 9, 10) ---


def test_log_gamma_sf_int_n3_y5_matches_closed_form() -> None:
    assert stats.log_gamma_sf_int(5.0, 3) == pytest.approx(
        -2.082229267915721, abs=1e-12
    )
    assert stats.log_gamma_sf_int(5.0, 3) == pytest.approx(
        math.log(18.5) - 5.0, abs=1e-12
    )


@pytest.mark.parametrize("y", [0.01, 0.7, 3.0, 50.0])
def test_log_gamma_sf_int_n1_equals_minus_y(y: float) -> None:
    assert stats.log_gamma_sf_int(y, 1) == pytest.approx(-y, abs=1e-12)


@pytest.mark.parametrize(("y", "n"), [(0.0, 5), (-1.0, 5), (0.0, 0)])
def test_log_gamma_sf_int_nonpositive_y_or_empty_returns_zero(
    y: float, n: int
) -> None:
    assert stats.log_gamma_sf_int(y, n) == 0.0


def test_log_gamma_sf_int_deep_tail_no_underflow() -> None:
    assert stats.log_gamma_sf_int(2000.0, 100) == pytest.approx(
        -1606.594122, abs=1e-6
    )
    lp = stats.log_gamma_sf_int(1e5, 10)
    expected = -1e5 + 9 * math.log(1e5) - math.lgamma(10) + math.log1p(9e-5)
    assert math.isfinite(lp)
    assert lp == pytest.approx(expected, abs=1e-6)


@pytest.mark.parametrize(
    ("y", "n"), [(0.3, 1), (2.0, 5), (30.0, 40), (60.0, 40), (150.0, 100)]
)
def test_log_gamma_sf_int_matches_scipy_gammaincc(y: float, n: int) -> None:
    assert stats.log_gamma_sf_int(y, n) == pytest.approx(
        math.log(gammaincc(n, y)), rel=1e-10, abs=1e-12
    )


def test_log_gamma_sf_int_nonincreasing_in_y_up_to_rounding() -> None:
    vals = [stats.log_gamma_sf_int(y, 40) for y in np.linspace(0, 200, 401)]
    assert np.all(np.diff(vals) <= 1e-12)
    assert np.all(np.diff(vals[200:]) < 0.0)
    assert vals[-1] < -50.0


@pytest.mark.parametrize(
    ("y", "n"), [(1.0, 0), (1.0, -1), (1.0, 2.5), (math.nan, 3)]
)
def test_log_gamma_sf_int_invalid_inputs_raise(y: float, n: int) -> None:
    with pytest.raises(ValueError):
        stats.log_gamma_sf_int(y, n)


def test_text_scores_values_and_range() -> None:
    np.testing.assert_allclose(
        stats.text_scores(np.array([0.0, 0.5, 0.75])),
        [0.0, math.log(2.0), math.log(4.0)],
    )
    with pytest.raises(ValueError):
        stats.text_scores(np.array([0.2, 1.0]))


# --- clipped likelihood (items 11-13) ---


def test_lr_coefficients_clip_and_limits() -> None:
    a = stats.lr_coefficients(np.array([1.0, 0.25, 0.0, 1.0 + 1e-7]))
    np.testing.assert_allclose(a, [0.0, 3.0, 1e12 - 1.0, 0.0])


@pytest.mark.parametrize("bad", [1.1, -0.1, math.nan])
def test_lr_coefficients_invalid_probability_raises(bad: float) -> None:
    with pytest.raises(ValueError):
        stats.lr_coefficients(np.array([0.5, bad]))


def test_lr_scores_clip_at_b() -> None:
    out = stats.lr_scores(
        np.array([0.0, 2.0, 0.5, math.inf]), np.array([1.0, 5.0, 2.0, 0.1])
    )
    np.testing.assert_allclose(out, [0.0, 8.0, 1.0, 8.0])
    with pytest.raises(ValueError):
        stats.lr_scores(np.array([math.inf]), np.array([0.0]))


@pytest.mark.parametrize(
    ("a", "lam", "proto"),
    [(9.0, 0.3, 0.29749), (0.5, 2.0, None), (100.0, 0.05, 0.68232)],
)
def test_lr_log_mgf_matches_monte_carlo(
    a: float, lam: float, proto: float | None
) -> None:
    rng = np.random.default_rng(11)
    x = np.minimum(a * rng.exponential(size=400_000), 8.0)
    vals = np.exp(-lam * x)
    se = vals.std() / math.sqrt(vals.size)
    m = math.exp(stats.lr_log_mgf(lam, np.array([a]))[0])
    assert abs(m - vals.mean()) <= 3.0 * se
    if proto is not None:
        assert m == pytest.approx(proto, abs=1e-5)


def test_lr_log_mgf_matches_draft_logaddexp_form() -> None:
    a = np.array([1e-6, 0.01, 0.5, 3.0, 9.0, 1e3, 1e12 - 1.0])
    for lam in [1e-8, 1e-3, 0.3, 2.0, 50.0, 1e6]:
        log_r = -(lam + 1.0 / a) * 8.0
        draft = np.logaddexp(
            np.log(-np.expm1(log_r)) - np.log1p(lam * a), log_r
        )
        np.testing.assert_allclose(
            stats.lr_log_mgf(lam, a), draft, rtol=1e-10, atol=1e-13
        )


def test_lr_log_mgf_degenerate_limits() -> None:
    out = stats.lr_log_mgf(0.7, np.array([0.0, math.inf]))
    np.testing.assert_allclose(out, [0.0, -0.7 * 8.0])
    np.testing.assert_array_equal(
        stats.lr_log_mgf(0.0, np.array([0.0, 2.0, math.inf])), 0.0
    )


def test_lr_moments_match_finite_differences() -> None:
    a = np.array([0.05, 0.7, 4.0, 60.0, 1e9])
    log_a, inv_a = np.log(a), 1.0 / a
    for lam in [0.01, 0.4, 3.0, 40.0]:
        h = 1e-5 * lam
        lo = stats._lr_moments(lam - h, log_a, inv_a, 8.0)
        hi = stats._lr_moments(lam + h, log_a, inv_a, 8.0)
        _, mu, var = stats._lr_moments(lam, log_a, inv_a, 8.0)
        d_log_m = (hi[0].sum() - lo[0].sum()) / (2 * h)
        d_mu = (hi[1].sum() - lo[1].sum()) / (2 * h)
        assert d_log_m == pytest.approx(-mu.sum(), rel=1e-6)
        assert d_mu == pytest.approx(-var.sum(), rel=1e-6)


def test_log_p_lr_n1_matches_closed_form() -> None:
    assert stats.log_p_lr(0.1, np.array([1.0])) == pytest.approx(
        -1.4025850929940, abs=1e-10
    )
    z, a = 0.3, 2.0
    expected = math.log(z / a) + 1.0 - z / a
    assert stats.log_p_lr(z, np.array([a])) == pytest.approx(expected, abs=1e-9)


def test_log_p_lr_at_or_above_null_mean_returns_zero() -> None:
    a = np.array([0.5, 3.0, 40.0])
    mu = float(np.sum(a * -np.expm1(-8.0 / a)))
    assert stats.log_p_lr(mu, a) == 0.0
    assert stats.log_p_lr(mu + 1.0, a) == 0.0
    assert stats.log_p_lr(mu * (1 - 1e-6), a) < 0.0


@pytest.mark.parametrize("z", [0.0, 1.0])
def test_log_p_lr_all_a_zero_returns_zero(z: float) -> None:
    assert stats.log_p_lr(z, np.zeros(5)) == 0.0
    assert stats.log_p_lr(z, np.array([])) == 0.0


def test_log_p_lr_zero_statistic_with_evidence_returns_minus_inf() -> None:
    assert stats.log_p_lr(0.0, np.array([0.0, 2.0])) == -math.inf


def test_log_p_lr_infinite_a_uses_point_mass_limit() -> None:
    assert stats.log_p_lr(8.0, np.array([math.inf])) == 0.0
    assert stats.log_p_lr(7.9, np.array([math.inf])) == -math.inf
    assert stats.log_p_lr(8.0, np.array([math.inf, 1.0])) == -math.inf
    shifted = stats.log_p_lr(8.1, np.array([math.inf, 1.0]))
    assert shifted == pytest.approx(stats.log_p_lr(0.1, np.array([1.0])))


@pytest.mark.parametrize(
    ("z", "a"),
    [(-0.1, [1.0]), (math.nan, [1.0]), (1.0, [-1.0]), (1.0, [math.nan])],
)
def test_log_p_lr_invalid_inputs_raise(z: float, a: list[float]) -> None:
    with pytest.raises(ValueError):
        stats.log_p_lr(z, np.array(a))


@pytest.mark.parametrize("z", [0.5, 5.0, 20.0, 60.0])
def test_log_p_lr_attains_grid_minimum(z: float) -> None:
    rng = np.random.default_rng(3)
    a = stats.lr_coefficients(rng.beta(0.6, 0.6, size=40))
    lp = stats.log_p_lr(z, a)
    grid = [_lr_objective(lam, z, a) for lam in np.logspace(-6, 7, 3001)]
    assert lp <= min(min(grid), 0.0) + 1e-9
    assert lp >= min(grid) - 1e-3


def test_log_p_lr_nondecreasing_in_z() -> None:
    rng = np.random.default_rng(4)
    a = stats.lr_coefficients(rng.beta(0.6, 0.6, size=30))
    vals = [stats.log_p_lr(z, a) for z in np.linspace(0.0, 80.0, 161)]
    assert vals[0] == -math.inf
    assert np.all(np.diff(vals[1:]) >= -1e-9)
    assert vals[-1] == 0.0


def test_log_p_lr_bound_dominates_monte_carlo_tail() -> None:
    a = stats.lr_coefficients(np.array([0.7, 0.4, 0.2, 0.1, 0.05, 0.02]))
    rng = np.random.default_rng(5)
    n_mc = 200_000
    z_mc = stats.lr_scores(a, rng.exponential(size=(n_mc, a.size))).sum(1)
    for level in [0.001, 0.01, 0.05, 0.2, 0.5]:
        z = float(np.quantile(z_mc, level))
        tail = float(np.mean(z_mc <= z))
        se = math.sqrt(tail * (1 - tail) / n_mc)
        assert math.exp(stats.log_p_lr(z, a)) >= tail - 4.0 * se


@pytest.mark.parametrize("z", [1e-14, 1e-3, 1.0, 50.0])
def test_log_p_lr_extreme_coefficients_no_nan(z: float) -> None:
    a = np.array([1e-12, 1e12 - 1.0, 1e300, 3.0])
    lp = stats.log_p_lr(z, a)
    assert not math.isnan(lp)
    assert lp <= 0.0


# --- race-match (items 14, 15) ---


def test_match_weights_golden_values() -> None:
    w = stats.match_weights(np.array([0.2, 0.6, 0.9, 0.95, 1.0]))
    np.testing.assert_allclose(
        w, [3.58351893845611, 1.79175946922805, 0.0, 0.0, 0.0], atol=1e-9
    )
    assert stats.match_weights(np.array([0.5]))[0] == pytest.approx(
        2.1972245773362196
    )


@pytest.mark.parametrize("bad", [0.0, -0.1, 1.1, math.nan])
def test_match_weights_invalid_pi_raises(bad: float) -> None:
    with pytest.raises(ValueError):
        stats.match_weights(np.array([0.3, bad]))


def test_top_candidates_ties_go_to_lowest_ids() -> None:
    ids, p = stats.top_candidates(np.array([0.1, 0.3, 0.3, 0.3, 0.0]), k=2)
    np.testing.assert_array_equal(ids, [1, 2])
    np.testing.assert_allclose(p, [0.3, 0.3])
    ids, _ = stats.top_candidates(np.array([0.5, 0.5]), k=4)
    np.testing.assert_array_equal(ids, [0, 1])


def test_match_candidates_observed_outside_top_is_appended() -> None:
    cs = stats.match_candidates(
        np.array([9, 2, 5]), np.array([0.4, 0.3, 0.1]), 7, 0.1
    )
    np.testing.assert_array_equal(cs.ids, [2, 5, 7, 9])
    np.testing.assert_allclose(cs.q, np.array([0.3, 0.1, 0.1, 0.4]) / 0.9)
    assert cs.obs == 2
    assert cs.pi == pytest.approx(0.1 / 0.9)


def test_match_candidates_observed_inside_top_is_deduplicated() -> None:
    cs = stats.match_candidates(
        np.array([9, 2, 5]), np.array([0.4, 0.3, 0.1]), 2, 0.3
    )
    np.testing.assert_array_equal(cs.ids, [2, 5, 9])
    assert cs.pi == pytest.approx(0.3 / 0.8)
    assert cs.q.sum() == pytest.approx(1.0)


def test_match_candidates_drops_zeros_and_floors_observed() -> None:
    cs = stats.match_candidates(np.array([1, 4]), np.array([1.0, 0.0]), 3, 0.0)
    np.testing.assert_array_equal(cs.ids, [1, 3])
    assert cs.pi == pytest.approx(1e-12 / (1.0 + 1e-12))


@pytest.mark.parametrize(
    ("ids", "p", "x", "p_obs"),
    [
        ([1, 1], [0.5, 0.2], 3, 0.1),
        ([1, 2], [0.5, 0.2], 2, 0.3),
        ([1, 2], [0.5, 1.5], 3, 0.1),
    ],
)
def test_match_candidates_invalid_inputs_raise(
    ids: list[int], p: list[float], x: int, p_obs: float
) -> None:
    with pytest.raises(ValueError):
        stats.match_candidates(np.array(ids), np.array(p), x, p_obs)


def test_match_indicator_hand_examples() -> None:
    q = np.array([0.5, 0.3, 0.2])
    cand = np.array([10, 20, 30])
    u = np.array([[0.5, 0.5, 0.5], [0.1, 0.9, 0.5], [0.1, 0.1, 0.99]])
    np.testing.assert_array_equal(
        stats.match_indicator(q, cand, 10, u), [True, False, False]
    )
    np.testing.assert_array_equal(
        stats.match_indicator(q, cand, 20, u), [False, True, False]
    )
    np.testing.assert_array_equal(
        stats.match_indicator(q, cand, 30, u), [False, False, True]
    )


def test_match_indicator_tie_goes_to_lowest_token_id() -> None:
    q = np.array([0.5, 0.5])
    cand = np.array([7, 3])
    u = np.array([[0.4, 0.4]])
    assert stats.match_indicator(q, cand, 3, u).tolist() == [True]
    assert stats.match_indicator(q, cand, 7, u).tolist() == [False]


def test_match_indicator_matches_gumbel_loop_and_shape() -> None:
    rng = np.random.default_rng(6)
    q = rng.dirichlet(np.full(65, 0.5))
    cand = rng.permutation(10_000)[:65]
    u = rng.random((4, 500, 65))
    x_obs = int(cand[np.argmax(q)])
    got = stats.match_indicator(q, cand, x_obs, u)
    assert got.shape == (4, 500)
    order = np.argsort(cand)
    gumbel = np.log(q[order]) - np.log(-np.log(u[..., order]))
    want = cand[order][np.argmax(gumbel, axis=-1)] == x_obs
    np.testing.assert_array_equal(got, want)
    assert 0 < got.sum() < got.size


def test_match_indicator_null_rate_equals_pi() -> None:
    rng = np.random.default_rng(7)
    q = rng.dirichlet(np.full(65, 0.3))
    cand = np.arange(65)
    x_obs = int(np.argsort(q)[-5])
    n = 100_000
    m = stats.match_indicator(q, cand, x_obs, rng.random((n, 65)))
    pi = q[x_obs]
    assert abs(m.mean() - pi) <= 4.0 * math.sqrt(pi * (1 - pi) / n)


def test_match_indicator_true_race_winner_always_matches() -> None:
    rng = np.random.default_rng(8)
    p = rng.dirichlet(np.full(300, 0.1))
    for _ in range(300):
        u = rng.random(300)
        with np.errstate(divide="ignore"):
            x = int(np.argmax(np.log(p) - np.log(-np.log(u))))
        cs = stats.match_candidates(*stats.top_candidates(p), x, p[x])
        assert stats.match_indicator(cs.q, cs.ids, x, u[cs.ids]).all()


@pytest.mark.parametrize(
    ("q", "cand", "x", "u"),
    [
        ([0.5, 0.5], [1, 2], 3, [[0.2, 0.3]]),
        ([0.5, 0.5], [1, 2], 1, [[0.2, 1.0]]),
        ([1.0, 0.0], [1, 2], 1, [[0.2, 0.3]]),
        ([0.5, 0.5], [1, 1], 1, [[0.2, 0.3]]),
        ([0.5, 0.5], [1, 2], 1, [[0.2, 0.3, 0.4]]),
    ],
)
def test_match_indicator_invalid_inputs_raise(
    q: list[float], cand: list[int], x: int, u: list[list[float]]
) -> None:
    with pytest.raises(ValueError):
        stats.match_indicator(np.array(q), np.array(cand), x, np.array(u))


def test_log_p_match_single_token_golden() -> None:
    w = math.log(9.0)
    assert stats.log_p_match(w, np.array([0.5]), np.array([w])) == (
        pytest.approx(math.log(0.5), abs=1e-12)
    )


def test_log_p_match_all_matched_golden() -> None:
    pi = np.array([0.5, 0.2, 0.4])
    w = stats.match_weights(pi)
    assert stats.log_p_match(float(w.sum()), pi, w) == pytest.approx(
        -3.2188758248682, abs=1e-12
    )


def test_log_p_match_edges() -> None:
    pi = np.array([0.5, 0.2, 0.4, 0.95])
    w = stats.match_weights(pi)
    w_max = float(w.sum())
    assert stats.log_p_match(0.0, pi, w) == 0.0
    assert stats.log_p_match(float(np.dot(pi, w)), pi, w) == 0.0
    assert stats.log_p_match(w_max + 1e-6, pi, w) == -math.inf
    assert stats.log_p_match(w_max * (1 + 1e-14), pi, w) == pytest.approx(
        math.log(0.04)
    )
    assert stats.log_p_match(0.0, np.array([]), np.array([])) == 0.0


def test_log_p_match_bound_dominates_exact_tail() -> None:
    rng = np.random.default_rng(9)
    pi = rng.uniform(0.02, 0.85, size=6)
    w = stats.match_weights(pi)
    configs = np.array(list(itertools.product([0, 1], repeat=6)))
    s_all = configs @ w
    prob = np.prod(np.where(configs == 1, pi, 1 - pi), axis=1)
    for s in np.unique(s_all):
        exact = prob[s_all >= s - 1e-12].sum()
        assert stats.log_p_match(float(s), pi, w) >= math.log(exact) - 1e-9
    assert stats.log_p_match(float(w.sum()), pi, w) == pytest.approx(
        math.log(np.prod(pi)), abs=1e-10
    )


@pytest.mark.parametrize("frac", [0.4, 0.7, 0.95])
def test_log_p_match_attains_grid_minimum(frac: float) -> None:
    rng = np.random.default_rng(10)
    pi = rng.uniform(0.01, 0.8, size=40)
    w = stats.match_weights(pi)
    s = frac * float(w.sum())
    lp = stats.log_p_match(s, pi, w)
    grid = [_match_objective(lam, s, pi, w) for lam in np.logspace(-5, 2, 4001)]
    assert lp <= min(min(grid), 0.0) + 1e-9
    assert lp >= min(grid) - 1e-3


def test_log_p_match_nonincreasing_in_s() -> None:
    rng = np.random.default_rng(12)
    pi = rng.uniform(0.01, 0.8, size=30)
    w = stats.match_weights(pi)
    s_grid = np.linspace(0.0, float(w.sum()), 201)
    vals = [stats.log_p_match(float(s), pi, w) for s in s_grid]
    assert vals[0] == 0.0
    assert np.all(np.diff(vals) <= 1e-9)
    assert vals[-1] == pytest.approx(float(np.log(pi).sum()))


def test_log_p_match_pi_one_with_positive_weight_no_nan() -> None:
    w_low = float(stats.match_weights(np.array([0.3]))[0])
    pi = np.array([1.0, 0.3])
    w = np.array([2.0, w_low])
    mid = stats.log_p_match(2.0 + 0.3 * w_low + 0.05, pi, w)
    assert math.isfinite(mid)
    assert math.log(0.3) < mid < 0.0
    assert stats.log_p_match(2.0 + 0.8 * w_low, pi, w) == pytest.approx(
        math.log(0.3)
    )
    assert stats.log_p_match(2.0 + w_low, pi, w) == pytest.approx(math.log(0.3))


def test_log_p_match_large_weights_stay_finite() -> None:
    pi = np.full(10, 1e-3)
    w = np.full(10, 50.0)
    w_max = float(w.sum())
    vals = [
        stats.log_p_match(f * w_max, pi, w) for f in [0.5, 0.9, 1 - 1e-9, 1.0]
    ]
    assert all(math.isfinite(v) for v in vals)
    assert np.all(np.diff(vals) <= 0.0)
    assert min(vals) == pytest.approx(10 * math.log(1e-3))
    assert all(v >= 10 * math.log(1e-3) - 1e-9 for v in vals)


@pytest.mark.parametrize(
    "pi",
    [
        [0.5, 0.9 - 1e-13],
        [0.5, 0.3, 0.9 - 1e-13],
        [0.2] * 5 + [0.9 - 1e-13] * 3,
    ],
)
def test_stats_match_wmax_tol_tiny_weight_miss_stays_conservative(
    pi: list[float],
) -> None:
    pi = np.array(pi)
    w = stats.match_weights(pi)
    assert w.min() < 1e-11
    configs = np.array(list(itertools.product([0, 1], repeat=pi.size)))
    s_all = configs @ w
    prob = np.prod(np.where(configs == 1, pi, 1 - pi), axis=1)
    for s in (float(np.dot(w, w > 1e-6)), float(w.sum())):
        exact = prob[s_all >= s - 1e-12].sum()
        assert stats.log_p_match(s, pi, w) >= math.log(exact) - 1e-12


def test_stats_match_wmax_tol_tiny_weight_miss_golden() -> None:
    pi = np.array([0.5, 0.9 - 1e-13])
    w = stats.match_weights(pi)
    assert stats.log_p_match(float(w[0]), pi, w) == pytest.approx(
        math.log(0.5), abs=1e-9
    )


def test_stats_match_wmax_tol_no_single_miss_reaches_s_exact() -> None:
    pi = np.array([0.5, 0.2])
    w = stats.match_weights(pi)
    s = float(w.sum() - 0.5 * w.min())
    assert stats.log_p_match(s, pi, w) == pytest.approx(math.log(0.1))


@pytest.mark.parametrize(
    ("s", "pi", "w"),
    [
        (-1.0, [0.5], [1.0]),
        (1.0, [0.0], [1.0]),
        (1.0, [0.5], [-1.0]),
        (1.0, [0.5], [math.inf]),
        (1.0, [0.5, 0.2], [1.0]),
    ],
)
def test_log_p_match_invalid_inputs_raise(
    s: float, pi: list[float], w: list[float]
) -> None:
    with pytest.raises(ValueError):
        stats.log_p_match(s, np.array(pi), np.array(w))


# --- null calibration (item 16) ---


def test_text_only_null_calibration() -> None:
    rng = np.random.default_rng(13)
    y = stats.text_scores(rng.random((20_000, 40))).sum(axis=1)
    lp = np.array([stats.log_gamma_sf_int(v, 40) for v in y])
    assert np.mean(lp <= LOG_1E2) <= 0.012
    rate = np.mean(lp <= math.log(0.1))
    assert abs(rate - 0.1) <= 4.0 * math.sqrt(0.09 / y.size)


def test_lr_null_calibration() -> None:
    rng = np.random.default_rng(14)
    lps = []
    for _ in range(4):
        a = stats.lr_coefficients(rng.beta(0.6, 0.6, size=40))
        z = stats.lr_scores(a, rng.exponential(size=(750, 40))).sum(axis=1)
        lps.extend(stats.log_p_lr(v, a) for v in z)
    assert np.mean(np.array(lps) <= LOG_1E2) <= 0.012


def test_match_null_calibration() -> None:
    rng = np.random.default_rng(15)
    n_keys = 750
    lps = []
    for _ in range(4):
        s = np.zeros(n_keys)
        pis = []
        for _ in range(40):
            p_hat = rng.dirichlet(np.full(200, 0.1))
            x = int(rng.choice(200, p=p_hat))
            cs = stats.match_candidates(
                *stats.top_candidates(p_hat), x, p_hat[x]
            )
            m = stats.match_indicator(
                cs.q, cs.ids, x, rng.random((n_keys, cs.ids.size))
            )
            s += stats.match_weights(np.array([cs.pi]))[0] * m
            pis.append(cs.pi)
        pi = np.array(pis)
        w = stats.match_weights(pi)
        lps.extend(stats.log_p_match(v, pi, w) for v in s)
    assert np.mean(np.array(lps) <= LOG_1E2) <= 0.012


# --- dual, Bonferroni, scan (items 17, 18) ---


def test_log_p_dual_doubles_the_smaller() -> None:
    lp = stats.log_p_dual(math.log(1e-4), math.log(3e-5))
    assert lp == pytest.approx(math.log(6e-5))
    assert stats.log_p_dual(math.log(0.9), math.log(0.8)) == 0.0
    with pytest.raises(ValueError):
        stats.log_p_dual(0.1, -1.0)


def test_log_bonferroni_spec_arithmetic() -> None:
    assert stats.log_bonferroni(
        math.log(3.90625e-17), 100_000 * 256
    ) == pytest.approx(math.log(1e-9))
    assert stats.log_bonferroni(-32 * math.log(2.0), 64) == pytest.approx(
        math.log(1.4901161193847656e-08)
    )
    assert stats.log_bonferroni(math.log(0.3), 10) == 0.0
    assert stats.log_bonferroni(-math.inf, 2**40) == -math.inf
    with pytest.raises(ValueError):
        stats.log_bonferroni(-1.0, 0.5)


def test_stats_bonferroni_bigint_factor_exact() -> None:
    assert stats.log_bonferroni(-5000.0, 2**2000) == pytest.approx(
        2000 * math.log(2.0) - 5000.0
    )
    assert stats.log_bonferroni(-1.0, 2**1100) == 0.0
    for bad in (math.inf, np.float64(math.inf), math.nan):
        with pytest.raises(ValueError):
            stats.log_bonferroni(-1.0, bad)


def test_log_union_bound_weighted_sum() -> None:
    lp = stats.log_union_bound(
        np.log(np.array([0.5, 1e-9, 1e-5])), np.array([0, 390, 2])
    )
    assert lp == pytest.approx(math.log(390e-9 + 2e-5))
    assert stats.log_union_bound(np.array([-1.0]), np.array([0])) == -math.inf
    assert stats.log_union_bound(np.array([-0.1]), np.array([5])) == 0.0
    with pytest.raises(ValueError):
        stats.log_union_bound(np.array([-1.0]), np.array([-1]))


def test_log_p_scan_weighted_bonferroni() -> None:
    windows = np.log(np.r_[1e-6, np.full(9, 0.5)])
    assert stats.log_p_scan(math.log(1e-4), windows) == pytest.approx(
        math.log(2e-5)
    )
    assert stats.log_p_scan(math.log(1e-8), windows) == pytest.approx(
        math.log(2e-8)
    )
    assert stats.log_p_scan(math.log(1e-4), []) == math.log(1e-4)
    assert stats.log_p_scan(math.log(0.9), np.log([0.9, 0.8])) == 0.0


def test_scan_windows_n100_golden() -> None:
    w = stats.scan_windows(100)
    assert len(w) == 19
    assert w[:2] == [(0, 32), (8, 40)]
    assert w[-1] == (28, 100)
    assert stats.scan_windows(32) == []
    assert stats.scan_windows(0) == []
    assert stats.scan_windows(33) == [(0, 32), (1, 33)]
    assert len(stats.scan_windows(200)) == 52


def test_scan_windows_lengths_use_floor_and_cover_tail() -> None:
    n = 600
    w = stats.scan_windows(n)
    lengths = sorted({e - s for s, e in w})
    assert lengths == [32, 48, 72, 108, 162, 243, 364, 546]
    for length in lengths:
        starts = [s for s, e in w if e - s == length]
        stride = length // 4
        assert starts[0] == 0
        assert starts[-1] == n - length
        assert all(0 < b - a <= stride for a, b in itertools.pairwise(starts))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"n": -1},
        {"n": 10, "L0": 0},
        {"n": 10, "ratio": 1.0},
        {"n": 10, "stride_frac": 0},
    ],
)
def test_scan_windows_invalid_arguments_raise(kwargs: dict) -> None:
    with pytest.raises(ValueError):
        stats.scan_windows(**kwargs)
