from __future__ import annotations

import ast
import math
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import binomtest
from sklearn.metrics import roc_auc_score

from senior_design_ai_safety import evalstats as es

Z95 = 1.959963984540054

# Newcombe, Stat. Med. 17:873-890 (1998), Table II, method 10 (score, no CC).
NEWCOMBE_DIFF_TABLE = [
    ((56, 70, 48, 80), (0.0524, 0.3339)),
    ((9, 10, 3, 10), (0.1705, 0.8090)),
    ((6, 7, 2, 7), (0.0582, 0.8062)),
    ((5, 56, 0, 29), (-0.0381, 0.1926)),
    ((0, 10, 0, 20), (-0.1611, 0.2775)),
    ((0, 10, 0, 10), (-0.2775, 0.2775)),
    ((10, 10, 0, 20), (0.6791, 1.0000)),
    ((10, 10, 0, 10), (0.6075, 1.0000)),
]

# Newcombe, Stat. Med. 17:857-872 (1998), Table II: method 3 (Wilson) and
# method 5 (Clopper-Pearson).
SINGLE_TABLE = [
    ((81, 263), (0.2553, 0.3662), (0.2527, 0.3676)),
    ((15, 148), (0.0624, 0.1605), (0.0578, 0.1617)),
    ((0, 20), (0.0000, 0.1611), (0.0000, 0.1684)),
    ((1, 29), (0.0061, 0.1718), (0.0009, 0.1776)),
]

# PPW experiments notes §12.1 tolerance table: p -> (lo, hi) of
# (ours - paper) at n_ours = 200 and n_paper in (200, 70, 20).
TOLERANCE_TABLE = {
    0.03: [(-0.038, 0.038), (-0.072, 0.040), (-0.179, 0.043)],
    0.26: [(-0.086, 0.086), (-0.126, 0.110), (-0.226, 0.156)],
    0.43: [(-0.096, 0.096), (-0.134, 0.129), (-0.221, 0.200)],
    0.62: [(-0.094, 0.094), (-0.125, 0.134), (-0.189, 0.225)],
    0.89: [(-0.062, 0.062), (-0.074, 0.101), (-0.093, 0.206)],
    0.97: [(-0.038, 0.038), (-0.040, 0.072), (-0.043, 0.179)],
}


def test_evalstats_imports_no_heavy_or_io() -> None:
    src = Path(es.__file__).read_text()
    allowed = {"__future__", "math", "operator", "collections", "dataclasses"}
    allowed |= {"numpy", "scipy"}
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.Import):
            mods = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            mods = [node.module or ""]
        else:
            continue
        for m in mods:
            assert m.split(".")[0] in allowed, m


# --- Wilson / Clopper-Pearson / one-sided bound ---


def test_wilson_ci_k0_n10_matches_closed_form() -> None:
    est = es.wilson_ci(0, 10)
    assert est.value == 0.0
    assert est.lo == 0.0
    assert est.hi == pytest.approx(Z95**2 / (10 + Z95**2), abs=1e-15)
    assert est.hi == pytest.approx(0.27753279986288926, abs=1e-12)


@pytest.mark.parametrize(("kn", "wilson", "exact"), SINGLE_TABLE)
def test_wilson_and_cp_newcombe_table_match(
    kn: tuple[int, int],
    wilson: tuple[float, float],
    exact: tuple[float, float],
) -> None:
    w = es.wilson_ci(*kn)
    c = es.clopper_pearson_ci(*kn)
    assert (w.lo, w.hi) == pytest.approx(wilson, abs=5e-5)
    assert (c.lo, c.hi) == pytest.approx(exact, abs=5e-5)


def test_wilson_and_cp_random_counts_match_scipy_binomtest() -> None:
    rng = np.random.default_rng(1)
    for _ in range(50):
        n = int(rng.integers(1, 500))
        k = int(rng.integers(0, n + 1))
        res = binomtest(k, n)
        sw = res.proportion_ci(0.95, method="wilson")
        sc = res.proportion_ci(0.95, method="exact")
        w, c = es.wilson_ci(k, n), es.clopper_pearson_ci(k, n)
        assert (w.lo, w.hi) == pytest.approx((sw.low, sw.high), abs=1e-12)
        assert (c.lo, c.hi) == pytest.approx((sc.low, sc.high), abs=1e-12)


def test_wilson_ci_mirror_counts_mirror_interval() -> None:
    a, b = es.wilson_ci(7, 40), es.wilson_ci(33, 40)
    assert a.lo == pytest.approx(1.0 - b.hi, abs=1e-15)
    assert a.hi == pytest.approx(1.0 - b.lo, abs=1e-15)
    full = es.wilson_ci(40, 40)
    assert full.hi == 1.0


def test_clopper_pearson_ci_boundaries_match_closed_form() -> None:
    zero, full = es.clopper_pearson_ci(0, 20), es.clopper_pearson_ci(20, 20)
    assert zero.lo == 0.0
    assert zero.hi == pytest.approx(1.0 - 0.025 ** (1 / 20), abs=1e-14)
    assert full.hi == 1.0
    assert full.lo == pytest.approx(0.025 ** (1 / 20), abs=1e-14)


def test_cp_upper_bound_zero_events_matches_e15_value() -> None:
    bound = es.cp_upper_bound(0, 20_592)
    assert bound == pytest.approx(1.0 - 0.05 ** (1 / 20_592), rel=1e-12)
    assert bound == pytest.approx(1.455e-4, abs=5e-8)


def test_cp_upper_bound_large_n_approaches_rule_of_three() -> None:
    n = 1_000_000
    assert n * es.cp_upper_bound(0, n) == pytest.approx(-math.log(0.05), 1e-5)
    assert n * es.cp_upper_bound(0, n) == pytest.approx(3.0, abs=0.01)


@pytest.mark.parametrize(("k", "n"), [(1, 30), (5, 200), (199, 200)])
def test_cp_upper_bound_equals_two_sided_hi_at_double_alpha(
    k: int, n: int
) -> None:
    assert es.cp_upper_bound(k, n, 0.05) == pytest.approx(
        es.clopper_pearson_ci(k, n, 0.10).hi, rel=1e-12
    )
    assert es.cp_upper_bound(n, n) == 1.0


@pytest.mark.parametrize(
    ("k", "n", "alpha"),
    [
        (-1, 10, 0.05),
        (11, 10, 0.05),
        (0, 0, 0.05),
        (1.5, 10, 0.05),
        (1, 10, 0.0),
        (1, 10, 1.0),
    ],
)
def test_binomial_intervals_invalid_inputs_raise(
    k: float, n: int, alpha: float
) -> None:
    for fn in (es.wilson_ci, es.clopper_pearson_ci, es.cp_upper_bound):
        with pytest.raises(ValueError):
            fn(k, n, alpha)


# --- Newcombe difference and replication consistency ---


@pytest.mark.parametrize(("counts", "expected"), NEWCOMBE_DIFF_TABLE)
def test_newcombe_diff_ci_table_ii_method10_matches(
    counts: tuple[int, int, int, int], expected: tuple[float, float]
) -> None:
    est = es.newcombe_diff_ci(*counts)
    k1, n1, k2, n2 = counts
    assert est.value == pytest.approx(k1 / n1 - k2 / n2, abs=1e-15)
    assert (est.lo, est.hi) == pytest.approx(expected, abs=5e-5)


def test_newcombe_diff_ci_swapped_samples_negates_interval() -> None:
    a, b = (
        es.newcombe_diff_ci(56, 70, 48, 80),
        es.newcombe_diff_ci(48, 80, 56, 70),
    )
    assert (a.lo, a.hi) == pytest.approx((-b.hi, -b.lo), abs=1e-15)


@pytest.mark.parametrize("p", sorted(TOLERANCE_TABLE))
def test_replication_consistent_tolerance_table_matches(p: float) -> None:
    k = round(p * 200)
    for n_paper, expected in zip(
        (200, 70, 20), TOLERANCE_TABLE[p], strict=True
    ):
        res = es.replication_consistent(k, 200, p, n_paper)
        assert res.method == "newcombe"
        assert res.p_paper == pytest.approx(p, abs=1e-15)
        assert res.consistent
        got = (res.interval.lo, res.interval.hi)
        assert got == pytest.approx(expected, abs=5e-4 + 1e-12)


def test_replication_consistent_043_n200_band_edges() -> None:
    def ok(k: int) -> bool:
        return es.replication_consistent(k, 200, 0.43, 200).consistent

    assert ok(106) and not ok(107)
    assert ok(67) and not ok(66)
    upper = es.replication_consistent(107, 200, 0.43, 200)
    assert upper.p_paper == pytest.approx(0.435, abs=1e-15)
    assert upper.interval.value == pytest.approx(0.1, abs=1e-12)
    assert upper.interval.lo > 0.0
    lower = es.replication_consistent(66, 200, 0.43, 200)
    assert lower.p_paper == pytest.approx(0.425, abs=1e-15)
    assert lower.interval.hi < 0.0


def test_replication_consistent_inside_rounding_interval_uses_ours() -> None:
    res = es.replication_consistent(432, 1000, 0.43, 70)
    assert res.p_paper == pytest.approx(0.432, abs=1e-15)
    assert res.interval.value == pytest.approx(0.0, abs=1e-15)
    assert res.consistent


def test_replication_consistent_boundary_one_uses_clopper_pearson() -> None:
    def ok(k: int) -> bool:
        return es.replication_consistent(k, 200, 1.0, 200).consistent

    assert [ok(k) for k in (195, 196, 197, 199, 200)] == [
        False,
        False,
        True,
        True,
        True,
    ]
    res = es.replication_consistent(197, 200, 1.0, 70)
    assert res.method == "clopper_pearson"
    assert res.p_paper == pytest.approx(0.995, abs=1e-15)
    assert res.interval.hi >= 0.995 > es.clopper_pearson_ci(196, 200).hi


def test_replication_consistent_boundary_zero_uses_clopper_pearson() -> None:
    def ok(k: int) -> bool:
        return es.replication_consistent(k, 200, 0.0, 200).consistent

    assert [ok(k) for k in (0, 1, 3, 4, 10)] == [True, True, True, False, False]
    assert es.replication_consistent(4, 200, 0.0, 200).p_paper == 0.005


@pytest.mark.parametrize(
    ("reported", "n_paper", "decimals"),
    [(0.435, 200, 2), (1.2, 200, 2), (-0.01, 200, 2), (0.43, 0, 2)],
)
def test_replication_consistent_invalid_inputs_raise(
    reported: float, n_paper: int, decimals: int
) -> None:
    with pytest.raises(ValueError):
        es.replication_consistent(10, 200, reported, n_paper, decimals=decimals)


def test_replication_consistent_three_decimals_accepts_finer_grid() -> None:
    res = es.replication_consistent(87, 200, 0.435, 200, decimals=3)
    assert res.p_paper == pytest.approx(0.435, abs=1e-15)
    assert res.consistent


# --- exact binomial test and Holm ---


def _log_tail_reference(x: int, n: int, r: float) -> float:
    terms = [
        math.lgamma(n + 1)
        - math.lgamma(k + 1)
        - math.lgamma(n - k + 1)
        + k * math.log(r)
        + (n - k) * math.log1p(-r)
        for k in range(x, n + 1)
    ]
    top = max(terms)
    return top + math.log(math.fsum(math.exp(t - top) for t in terms))


def test_log_p_binom_upper_hand_values() -> None:
    assert es.log_p_binom_upper(0, 10, 0.1) == 0.0
    assert es.log_p_binom_upper(1, 10, 0.1) == pytest.approx(
        math.log(1 - 0.9**10), abs=1e-14
    )
    assert es.log_p_binom_upper(10, 10, 0.5) == pytest.approx(
        -10 * math.log(2), abs=1e-12
    )


def test_log_p_binom_upper_successive_tails_differ_by_pmf() -> None:
    n, r = 30, 0.2
    for x in range(n):
        diff = math.exp(es.log_p_binom_upper(x, n, r)) - math.exp(
            es.log_p_binom_upper(x + 1, n, r)
        )
        pmf = math.comb(n, x) * r**x * (1 - r) ** (n - x)
        assert diff == pytest.approx(pmf, rel=1e-9, abs=1e-15)


@pytest.mark.parametrize(
    ("x", "n", "r"),
    [(40, 100_000, 1e-4), (3_000, 100_000, 1e-4), (300, 400, 0.1)],
)
def test_log_p_binom_upper_deep_tail_matches_reference(
    x: int, n: int, r: float
) -> None:
    got = es.log_p_binom_upper(x, n, r)
    assert math.isfinite(got)
    assert got == pytest.approx(_log_tail_reference(x, n, r), rel=1e-9)


def test_log_p_binom_upper_monotone_across_underflow_switch() -> None:
    xs = range(240, 290)
    vals = [es.log_p_binom_upper(x, 1_000, 0.01) for x in xs]
    assert all(b < a for a, b in zip(vals, vals[1:], strict=False))
    assert vals[0] > math.log(1e-280) > vals[-1]
    ref = [_log_tail_reference(x, 1_000, 0.01) for x in xs]
    np.testing.assert_allclose(vals, ref, rtol=1e-9)


def test_log_p_binom_upper_degenerate_rates() -> None:
    assert es.log_p_binom_upper(1, 10, 0.0) == -math.inf
    assert es.log_p_binom_upper(0, 10, 0.0) == 0.0
    assert es.log_p_binom_upper(10, 10, 1.0) == 0.0
    with pytest.raises(ValueError):
        es.log_p_binom_upper(11, 10, 0.1)
    with pytest.raises(ValueError):
        es.log_p_binom_upper(1, 10, 1.5)


def test_holm_adjust_hand_example() -> None:
    p = np.array([0.01, 0.04, 0.03, 0.005])
    adj = np.exp(es.holm_adjust(np.log(p)))
    np.testing.assert_allclose(adj, [0.03, 0.06, 0.06, 0.02], rtol=1e-12)
    assert es.holm_reject(np.log(p), 0.05).tolist() == [
        True,
        False,
        False,
        True,
    ]


def _holm_stepdown(p: np.ndarray, alpha: float) -> np.ndarray:
    m = p.size
    reject = np.zeros(m, dtype=bool)
    for rank, i in enumerate(np.argsort(p, kind="stable")):
        if p[i] > alpha / (m - rank):
            break
        reject[i] = True
    return reject


def test_holm_reject_matches_stepdown_definition() -> None:
    rng = np.random.default_rng(2)
    for _ in range(200):
        m = int(rng.integers(1, 12))
        p = np.where(rng.random(m) < 0.5, rng.random(m) * 0.02, rng.random(m))
        for alpha in (0.01, 0.05):
            np.testing.assert_array_equal(
                es.holm_reject(np.log(p), alpha), _holm_stepdown(p, alpha)
            )


def test_holm_adjust_bounds_and_degenerate_cases() -> None:
    lp = np.log(np.array([0.2, 0.2, 0.9, 1e-300]))
    adj = es.holm_adjust(lp)
    assert (adj >= lp).all() and (adj <= 0.0).all()
    assert adj[0] == adj[1]
    assert es.holm_adjust([math.log(0.3)])[0] == pytest.approx(math.log(0.3))
    assert es.holm_adjust([-math.inf, -1.0])[0] == -math.inf
    for bad in ([0.1], [math.nan], [[-1.0]]):
        with pytest.raises(ValueError):
            es.holm_adjust(bad)


# --- weighted statistics and bootstrap ---


def test_weighted_stats_equal_statistics_of_repeated_values() -> None:
    rng = np.random.default_rng(3)
    x = rng.normal(size=9)
    x_inf = np.append(x, [np.inf, np.inf])
    w = rng.integers(0, 4, size=(300, x_inf.size)).astype(float)
    w[:, 0] += 1
    med = es.weighted_median(x_inf, w)
    mean = es.weighted_mean(x, w[:, : x.size] + 1)
    for i in range(w.shape[0]):
        reps = np.repeat(x_inf, w[i].astype(int))
        assert med[i] == np.median(reps)
        ref = np.repeat(x, (w[i, : x.size] + 1).astype(int)).mean()
        assert mean[i] == pytest.approx(ref, rel=1e-12)


def test_weighted_mean_rejects_inf_and_bad_shapes() -> None:
    with pytest.raises(ValueError):
        es.weighted_mean(np.array([1.0, np.inf]), np.ones((1, 2)))
    with pytest.raises(ValueError):
        es.weighted_mean(np.array([1.0, 2.0]), np.ones((1, 3)))


def test_percentile_inverted_cdf_order_statistics() -> None:
    reps = np.random.default_rng(4).permutation(np.arange(1.0, 10_001.0))
    assert es._percentile(reps, 0.05) == (250.0, 9750.0)
    assert es._percentile(reps, 0.10) == (500.0, 9500.0)


def test_bootstrap_ci_seeded_is_deterministic_and_seed_dependent() -> None:
    x = np.random.default_rng(5).normal(size=60)
    a = es.bootstrap_ci(x, n_boot=2_000, seed=7)
    assert a == es.bootstrap_ci(x, n_boot=2_000, seed=7)
    assert a != es.bootstrap_ci(x, n_boot=2_000, seed=8)
    assert a.value == pytest.approx(x.mean(), rel=1e-12)
    assert a.lo < a.value < a.hi


def test_bootstrap_ci_normal_mean_width_matches_analytic() -> None:
    x = np.random.default_rng(6).normal(size=400)
    est = es.bootstrap_ci(x, n_boot=4_000, seed=0)
    half = (est.hi - est.lo) / 2
    assert half == pytest.approx(Z95 * x.std() / 20.0, rel=0.1)


def test_cluster_bootstrap_singleton_labels_reproduce_naive_exactly() -> None:
    x = np.random.default_rng(8).exponential(size=50)
    naive = es.bootstrap_ci(x, n_boot=3_000, seed=1)
    labelled = es.bootstrap_ci(
        x, clusters=np.arange(50) * 3 + 10, n_boot=3_000, seed=1
    )
    assert naive == labelled


def test_cluster_bootstrap_shuffled_singletons_match_naive_in_law() -> None:
    x = np.random.default_rng(9).exponential(size=200)
    labels = np.random.default_rng(10).permutation(200).astype(str)
    naive = es.bootstrap_ci(x, n_boot=10_000, seed=1)
    shuffled = es.bootstrap_ci(x, clusters=labels, n_boot=10_000, seed=1)
    assert shuffled.value == naive.value
    assert shuffled.lo == pytest.approx(naive.lo, abs=0.02)
    assert shuffled.hi == pytest.approx(naive.hi, abs=0.02)


def test_cluster_bootstrap_duplicated_values_equal_cluster_naive() -> None:
    g = np.random.default_rng(11).normal(size=40)
    obs = np.repeat(g, 5)
    clustered = es.bootstrap_ci(
        obs, clusters=np.repeat(np.arange(40), 5), n_boot=5_000, seed=3
    )
    naive_obs = es.bootstrap_ci(obs, n_boot=5_000, seed=3)
    on_clusters = es.bootstrap_ci(g, n_boot=5_000, seed=3)
    assert clustered.value == pytest.approx(on_clusters.value, rel=1e-12)
    assert clustered.lo == pytest.approx(on_clusters.lo, rel=1e-12)
    assert clustered.hi == pytest.approx(on_clusters.hi, rel=1e-12)
    assert (naive_obs.hi - naive_obs.lo) < 0.6 * (clustered.hi - clustered.lo)


@pytest.mark.parametrize(
    ("values", "clusters"),
    [
        ([], None),
        ([1.0, math.nan], None),
        ([1.0, 2.0], ["a", "a"]),
        ([1.0, 2.0], ["a"]),
        ([3.0], None),
    ],
)
def test_bootstrap_ci_invalid_samples_raise(
    values: list[float], clusters: list[str] | None
) -> None:
    with pytest.raises(ValueError):
        es.bootstrap_ci(values, clusters=clusters, n_boot=10)


def test_bootstrap_ci_stat_with_wrong_shape_raises() -> None:
    with pytest.raises(ValueError):
        es.bootstrap_ci([1.0, 2.0, 3.0], lambda v, w: w, n_boot=10)


def test_paired_bootstrap_diff_constant_shift_gives_degenerate_ci() -> None:
    b = np.random.default_rng(12).normal(size=80)
    est = es.paired_bootstrap_diff_ci(b + 0.25, b, n_boot=2_000, seed=0)
    assert (est.value, est.lo, est.hi) == pytest.approx((0.25,) * 3, abs=1e-12)


def test_paired_bootstrap_diff_mean_equals_bootstrap_of_differences() -> None:
    rng = np.random.default_rng(13)
    a, b = rng.normal(size=70), rng.normal(size=70)
    paired = es.paired_bootstrap_diff_ci(a, b, n_boot=3_000, seed=4)
    direct = es.bootstrap_ci(a - b, n_boot=3_000, seed=4)
    assert (paired.value, paired.lo, paired.hi) == pytest.approx(
        (direct.value, direct.lo, direct.hi), rel=1e-10
    )


def test_paired_bootstrap_diff_unequal_lengths_raise() -> None:
    with pytest.raises(ValueError):
        es.paired_bootstrap_diff_ci([1.0, 2.0], [1.0, 2.0, 3.0])


# --- geometric means ---


def test_geomean_ci_point_and_exp_equivariance() -> None:
    assert es.geomean_ci([1.0, 100.0], n_boot=50).value == pytest.approx(10.0)
    x = np.random.default_rng(14).lognormal(2.0, 0.5, size=70)
    est = es.geomean_ci(x, n_boot=2_000, seed=2)
    on_logs = es.bootstrap_ci(np.log(x), n_boot=2_000, seed=2)
    assert est.value == pytest.approx(math.exp(on_logs.value), rel=1e-12)
    assert est.lo == pytest.approx(math.exp(on_logs.lo), rel=1e-12)
    assert est.hi == pytest.approx(math.exp(on_logs.hi), rel=1e-12)


def test_geomean_ratio_ci_paired_exact_ratio_is_degenerate() -> None:
    b = np.random.default_rng(15).lognormal(2.0, 0.5, size=70)
    est = es.geomean_ratio_ci(2.0 * b, b, paired=True, n_boot=1_000)
    assert (est.value, est.lo, est.hi) == pytest.approx((2.0,) * 3, rel=1e-12)


def test_geomean_ratio_ci_unpaired_covers_true_ratio() -> None:
    rng = np.random.default_rng(16)
    a = rng.lognormal(math.log(14.13), 0.4, size=300)
    b = rng.lognormal(math.log(8.2), 0.4, size=300)
    est = es.geomean_ratio_ci(a, b, paired=False, n_boot=4_000, seed=1)
    ga, gb = math.exp(np.log(a).mean()), math.exp(np.log(b).mean())
    assert est.value == pytest.approx(ga / gb, rel=1e-12)
    assert est.lo < 14.13 / 8.2 < est.hi
    assert est == es.geomean_ratio_ci(a, b, paired=False, n_boot=4_000, seed=1)


def test_geomean_ratio_ci_invalid_inputs_raise() -> None:
    with pytest.raises(ValueError):
        es.geomean_ci([1.0, 0.0])
    with pytest.raises(ValueError):
        es.geomean_ratio_ci([1.0, 2.0], [1.0], paired=True)
    with pytest.raises(ValueError):
        es.geomean_ratio_ci(
            [1.0, 2.0], [1.0, 3.0], paired=False, clusters=[0, 1]
        )


# --- detector metrics ---


def test_auroc_hand_example_with_tie() -> None:
    assert es.auroc([3.0, 2.0], [2.0, 1.0]) == pytest.approx(3.5 / 4)


def test_auroc_with_ties_equals_probabilistic_definition_and_sklearn() -> None:
    rng = np.random.default_rng(17)
    for _ in range(20):
        pos = rng.integers(0, 6, size=int(rng.integers(1, 40))).astype(float)
        neg = rng.integers(0, 5, size=int(rng.integers(1, 40))).astype(float)
        diff = pos[:, None] - neg[None, :]
        brute = ((diff > 0) + 0.5 * (diff == 0)).mean()
        got = es.auroc(pos, neg)
        assert got == pytest.approx(brute, abs=1e-12)
        labels = np.r_[np.ones(pos.size), np.zeros(neg.size)]
        sk = roc_auc_score(labels, np.r_[pos, neg])
        assert got == pytest.approx(sk, abs=1e-12)


def test_auroc_degenerate_orderings() -> None:
    assert es.auroc([5.0, 6.0], [1.0, 2.0]) == 1.0
    assert es.auroc([1.0, 2.0], [5.0, 6.0]) == 0.0
    assert es.auroc([1.0, 1.0], [1.0, 1.0, 1.0]) == 0.5
    with pytest.raises(ValueError):
        es.auroc([], [1.0])
    with pytest.raises(ValueError):
        es.auroc([math.nan], [1.0])


def test_threshold_at_fpr_distinct_scores_hits_target() -> None:
    calib = np.random.default_rng(18).permutation(np.arange(1.0, 101.0))
    tau = es.threshold_at_fpr(calib, 0.05)
    assert tau == 95.0
    assert (calib > tau).mean() == 0.05


def test_threshold_at_fpr_floor_is_robust_to_float_product() -> None:
    assert 0.29 * 100 < 29
    calib = np.arange(1.0, 101.0)
    tau = es.threshold_at_fpr(calib, 0.29)
    assert (calib > tau).sum() == 29


def test_threshold_at_fpr_ties_and_small_sets_stay_conservative() -> None:
    tied = np.r_[np.zeros(80), np.full(20, 5.0)]
    tau = es.threshold_at_fpr(tied, 0.10)
    assert tau == 5.0 and (tied > tau).mean() == 0.0
    tau_small = es.threshold_at_fpr(np.arange(999.0), 0.001)
    assert tau_small == 998.0
    assert es.threshold_at_fpr(np.arange(150.0), 0.01) == 148.0
    for bad in (0.0, 1.0):
        with pytest.raises(ValueError):
            es.threshold_at_fpr([1.0, 2.0], bad)


def test_tpr_at_fpr_uses_calibration_threshold_on_test_sets() -> None:
    calib = np.arange(100.0)
    op = es.tpr_at_fpr(
        pos=[99.5, 120.0, 50.0, 98.5],
        neg=[10.0, 98.5, 99.0, 200.0],
        calib_neg=calib,
        fpr=0.01,
    )
    assert op.threshold == 98.0
    assert (op.tpr, op.fpr) == (0.75, 0.75)
    assert (op.n_pos, op.n_neg) == (4, 4)
    assert op.g_mean_sq == pytest.approx(0.75 * 0.25)


def test_g_mean_sq_hand_value_and_range() -> None:
    assert es.g_mean_sq(0.8, 0.95) == pytest.approx(0.76)
    with pytest.raises(ValueError):
        es.g_mean_sq(1.1, 0.5)


def test_false_alarms_per_1000_scales_wilson() -> None:
    zero = es.false_alarms_per_1000(0, 1000)
    assert (zero.value, zero.lo) == (0.0, 0.0)
    assert zero.hi == pytest.approx(1000 * Z95**2 / (1000 + Z95**2), rel=1e-12)
    five = es.false_alarms_per_1000(5, 2000)
    w = es.wilson_ci(5, 2000)
    assert (five.value, five.lo, five.hi) == pytest.approx(
        (2.5, 1000 * w.lo, 1000 * w.hi)
    )


# --- distinct-n ---


def test_distinct_n_pooled_counts_over_total_words() -> None:
    texts = ["a b a b", "a b c"]
    assert es.distinct_n(texts, 1) == pytest.approx(3 / 7)
    assert es.distinct_n(texts, 2) == pytest.approx(3 / 7)


def test_distinct_n_bigrams_never_cross_text_boundaries() -> None:
    assert es.distinct_n(["a b", "c d"], 2) == pytest.approx(2 / 4)
    assert es.distinct_n(["x  y\n x"], 2) == pytest.approx(2 / 3)


def test_distinct_n_invalid_inputs_raise() -> None:
    with pytest.raises(ValueError):
        es.distinct_n(["", "  "], 1)
    with pytest.raises(ValueError):
        es.distinct_n(["a b"], 0)
    with pytest.raises(ValueError):
        es.distinct_n("a b", 1)


# --- entropy and evidence per token ---


def test_entropy_and_evidence_uniform_closed_forms() -> None:
    p = np.full(4, 0.25)
    assert es.token_entropy(p) == pytest.approx(math.log(4), abs=1e-15)
    assert es.token_entropy(p, bits=True) == pytest.approx(2.0, abs=1e-15)
    assert es.evidence_per_token(p) == pytest.approx(
        math.log(4) - 1 + 0.25, abs=1e-15
    )
    assert es.evidence_per_token(p, bits=True) == pytest.approx(
        (math.log(4) - 0.75) / math.log(2), abs=1e-15
    )


def test_entropy_and_evidence_one_hot_are_zero() -> None:
    p = np.array([0.0, 1.0, 0.0])
    assert es.token_entropy(p) == 0.0
    assert es.evidence_per_token(p) == 0.0


def test_evidence_per_token_batch_matches_rowwise_and_is_nonnegative() -> None:
    p = np.random.default_rng(19).dirichlet(np.full(30, 0.3), size=(4, 5))
    d = es.evidence_per_token(p)
    assert d.shape == (4, 5)
    assert (d >= 0.0).all()
    row = p[2, 3]
    expected = float(np.sum(row * (row - 1 - np.log(row))))
    assert d[2, 3] == pytest.approx(expected, rel=1e-12)
    assert es.evidence_per_token([0.5, 0.5]) == pytest.approx(math.log(2) - 0.5)


def test_evidence_per_token_equals_race_llr_mean_monte_carlo() -> None:
    rng = np.random.default_rng(20)
    p = rng.dirichlet(np.full(50, 0.3))
    u = rng.random((100_000, 50))
    win = np.argmax(np.log(u) / p, axis=1)
    e = -np.log(u[np.arange(u.shape[0]), win])
    pw = p[win]
    llr = -(1.0 / pw - 1.0) * e - np.log(pw)
    se = llr.std() / math.sqrt(llr.size)
    assert abs(llr.mean() - es.evidence_per_token(p)) < 4 * se


@pytest.mark.parametrize(
    "p", [[0.5, 0.6], [1.2, -0.2], [0.5, math.nan, 0.5], [], 0.5]
)
def test_entropy_invalid_distributions_raise(p: object) -> None:
    with pytest.raises(ValueError):
        es.token_entropy(p)
    with pytest.raises(ValueError):
        es.evidence_per_token(p)


# --- tokens-to-detect ---

GRID = [50, 100, 150, 200]
ACCEPTED = np.array(
    [
        [False, True, False, True],
        [False, False, False, False],
        [True, True, True, True],
        [True, False, True, True],
        [False, True, True, False],
    ]
)


def test_tokens_to_detect_first_acceptance() -> None:
    got = es.tokens_to_detect(GRID, ACCEPTED)
    np.testing.assert_array_equal(got, [100, np.inf, 50, 50, 100])


def test_tokens_to_detect_stable_acceptance() -> None:
    got = es.tokens_to_detect(GRID, ACCEPTED, stable=True)
    np.testing.assert_array_equal(got, [200, np.inf, 50, 150, np.inf])


@pytest.mark.parametrize(
    ("lengths", "accepted"),
    [
        ([50, 50, 100, 150], ACCEPTED),
        ([0, 50, 100, 150], ACCEPTED),
        ([50.0, 100.0, 150.0, 200.0], ACCEPTED),
        (GRID, ACCEPTED.astype(int)),
        (GRID[:3], ACCEPTED),
    ],
)
def test_tokens_to_detect_invalid_inputs_raise(
    lengths: list[float], accepted: np.ndarray
) -> None:
    with pytest.raises(ValueError):
        es.tokens_to_detect(lengths, accepted)


def test_summarize_tokens_to_detect_median_and_never_fraction() -> None:
    s = es.summarize_tokens_to_detect(
        [50.0, 100.0, np.inf, 100.0, 150.0], n_boot=2_000, seed=0
    )
    assert s.median.value == 100.0
    assert s.frac_never == pytest.approx(0.2)
    assert s.n == 5
    assert s.median.lo <= 100.0 <= s.median.hi


def test_summarize_tokens_to_detect_mostly_never_gives_inf_median() -> None:
    s = es.summarize_tokens_to_detect(
        [50.0, np.inf, np.inf, np.inf], n_boot=500, seed=0
    )
    assert s.median.value == np.inf and s.median.hi == np.inf
    assert s.frac_never == 0.75
    with pytest.raises(ValueError):
        es.summarize_tokens_to_detect([50.0, -np.inf])
