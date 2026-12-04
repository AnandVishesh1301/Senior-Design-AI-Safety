"""Evaluation statistics shared by the PPW, MAS and probe workstreams.

Binomial intervals and tests, Holm correction, percentile and cluster
bootstrap, detector metrics, distinct-n, token entropy and PPW evidence
per token, tokens-to-detect and geometric-mean perplexity. Pure
numpy/scipy. Test p-values are float64 log p; every interval is a
two-sided 1 - alpha interval.

Sources:
    Wilson score interval and Clopper-Pearson interval: Newcombe, Stat.
        Med. 17:857-872 (1998), methods 3 and 5, Table II.
    Hybrid-score difference interval: Newcombe, Stat. Med. 17:873-890
        (1998), method 10, Table II.
    Beta-quantile form of Clopper-Pearson: Brown, Cai and DasGupta,
        Stat. Sci. 16:101-133 (2001).
    Holm, Scand. J. Stat. 6:65-70 (1979).
    Percentile bootstrap: Efron and Tibshirani, An Introduction to the
        Bootstrap (1993), ch. 13. Clusters (episodes, prompts) are the
        resampling unit: Miller, arXiv 2411.00640.
    AUROC = Mann-Whitney U / (n_pos n_neg) with ties counted 1/2.
    distinct-n: Li et al., arXiv 1510.03055, Table 2 caption.
    g-mean^2 = TPR x TNR: Guan et al., arXiv 2512.18311.
    Evidence per token d(p) = H(p) - 1 + sum p^2: Three Bricks (arXiv
        2308.00113) App. A; PPW scaling notes §3.1.
    Tokens-to-detect: MarkMyWords (arXiv 2312.00273) §IV-B; PPW scaling
        notes §5.2.
    Replication consistency rule: PPW experiments notes §12.1.
"""

from __future__ import annotations

import math
import operator
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
from scipy.special import betaincinv, logsumexp, ndtri, xlogy
from scipy.stats import binom, rankdata

WeightedStat = Callable[[np.ndarray, np.ndarray], np.ndarray]

N_BOOT = 10_000
PROB_SUM_TOL = 1e-4
REPORTED_GRID_TOL = 1e-6

_BLOCK_ELEMS = 1 << 22
_SF_FLOOR = 1e-280
_FLOOR_EPS = 1e-9
_LN2 = math.log(2.0)


@dataclass(frozen=True)
class Estimate:
    """A point estimate with a two-sided confidence interval.

    Attributes:
        value: Point estimate.
        lo: Lower confidence limit.
        hi: Upper confidence limit.
    """

    value: float
    lo: float
    hi: float

    def contains(self, x: float) -> bool:
        """Return whether x lies in the closed interval [lo, hi]."""
        return self.lo <= x <= self.hi


@dataclass(frozen=True)
class Consistency:
    """Outcome of the per-target replication consistency check.

    Attributes:
        consistent: The check passed.
        method: "newcombe" (interior reported value) or
            "clopper_pearson" (reported 0 or 1).
        p_ours: Our proportion k / n.
        p_paper: The reported proportion the check was evaluated at: the
            point of the reported value's rounding interval closest to
            p_ours.
        interval: Newcombe CI of p_ours - p_paper, or the
            Clopper-Pearson CI of p_ours.
    """

    consistent: bool
    method: str
    p_ours: float
    p_paper: float
    interval: Estimate


@dataclass(frozen=True)
class OperatingPoint:
    """A detector operating point at a calibrated threshold.

    Attributes:
        threshold: Scores strictly above it are flagged.
        tpr: Flagged fraction of the positives.
        fpr: Flagged fraction of the test negatives.
        n_pos: Number of positives.
        n_neg: Number of test negatives.
    """

    threshold: float
    tpr: float
    fpr: float
    n_pos: int
    n_neg: int

    @property
    def g_mean_sq(self) -> float:
        """The g-mean^2 = TPR x TNR at this operating point."""
        return g_mean_sq(self.tpr, 1.0 - self.fpr)


@dataclass(frozen=True)
class TokensToDetect:
    """Summary of per-trial tokens-to-detect.

    Attributes:
        median: Median over trials (inf when most trials never accept)
            with its percentile-bootstrap CI.
        frac_never: Fraction of trials never accepted on the grid.
        n: Number of trials.
    """

    median: Estimate
    frac_never: float
    n: int


def _count(value: int, name: str) -> int:
    try:
        n = operator.index(value)
    except TypeError as err:
        raise ValueError(f"{name} must be an integer, got {value!r}") from err
    if n < 0:
        raise ValueError(f"{name} must be >= 0, got {n}")
    return n


def _counts(k: int, n: int) -> tuple[int, int]:
    k, n = _count(k, "k"), _count(n, "n")
    if n == 0:
        raise ValueError("n must be >= 1")
    if k > n:
        raise ValueError(f"k = {k} exceeds n = {n}")
    return k, n


def _alpha(alpha: float) -> float:
    a = float(alpha)
    if not 0.0 < a < 1.0:
        raise ValueError(f"alpha must be in (0, 1), got {alpha!r}")
    return a


def _unit_interval(x: float, name: str) -> float:
    v = float(x)
    if not 0.0 <= v <= 1.0:
        raise ValueError(f"{name} must be in [0, 1], got {x!r}")
    return v


def _z(alpha: float) -> float:
    return float(ndtri(1.0 - alpha / 2.0))


def _scores(values: Sequence[float] | np.ndarray, name: str) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError(f"{name} must be a non-empty 1-D array")
    if np.isnan(arr).any():
        raise ValueError(f"{name} contains NaN")
    return arr


def _wilson(p: float, n: float, z: float) -> tuple[float, float]:
    z2 = z * z
    root = z * math.sqrt(z2 + 4.0 * n * p * (1.0 - p))
    lo = 2.0 * n * p * p / (2.0 * n * p + z2 + root)
    q = 1.0 - p
    hi = 1.0 - 2.0 * n * q * q / (2.0 * n * q + z2 + root)
    return lo, hi


def _newcombe(p1: float, n1: float, p2: float, n2: float, z: float) -> Estimate:
    l1, u1 = _wilson(p1, n1, z)
    l2, u2 = _wilson(p2, n2, z)
    d = p1 - p2
    return Estimate(
        d, d - math.hypot(p1 - l1, u2 - p2), d + math.hypot(u1 - p1, p2 - l2)
    )


def wilson_ci(k: int, n: int, alpha: float = 0.05) -> Estimate:
    """Return the Wilson score interval for a binomial proportion.

    Newcombe (1998a) method 3, in the cancellation-free form
    lo = 2 n p^2 / (2 n p + z^2 + z sqrt(z^2 + 4 n p (1 - p))) and the
    mirror image for hi, so k = 0 gives lo = 0 and k = n gives hi = 1
    exactly.

    Args:
        k: Successes.
        n: Trials.
        alpha: 1 - confidence level.

    Returns:
        k / n with its interval.

    Raises:
        ValueError: If k, n are not integers with 0 <= k <= n, n >= 1, or
            alpha is not in (0, 1).
    """
    k, n = _counts(k, n)
    lo, hi = _wilson(k / n, n, _z(_alpha(alpha)))
    return Estimate(k / n, lo, hi)


def clopper_pearson_ci(k: int, n: int, alpha: float = 0.05) -> Estimate:
    """Return the Clopper-Pearson ("exact") interval for a proportion.

    lo = Beta^{-1}(alpha/2; k, n - k + 1) (0 when k = 0) and
    hi = Beta^{-1}(1 - alpha/2; k + 1, n - k) (1 when k = n).

    Args:
        k: Successes.
        n: Trials.
        alpha: 1 - confidence level.

    Returns:
        k / n with its interval.

    Raises:
        ValueError: If k, n are not integers with 0 <= k <= n, n >= 1, or
            alpha is not in (0, 1).
    """
    k, n = _counts(k, n)
    a = _alpha(alpha)
    lo = 0.0 if k == 0 else float(betaincinv(k, n - k + 1, a / 2.0))
    hi = 1.0 if k == n else float(betaincinv(k + 1, n - k, 1.0 - a / 2.0))
    return Estimate(k / n, lo, hi)


def cp_upper_bound(k: int, n: int, alpha: float = 0.05) -> float:
    """Return the one-sided Clopper-Pearson upper bound of a rate.

    For k = 0 this is 1 - alpha^(1/n), about 3/n at alpha = 0.05 (the
    rule of three).

    Args:
        k: Events (e.g. misattributions, false alarms).
        n: Trials.
        alpha: 1 - confidence level of the one-sided bound.

    Returns:
        Upper confidence bound of the event rate.

    Raises:
        ValueError: If k, n are not integers with 0 <= k <= n, n >= 1, or
            alpha is not in (0, 1).
    """
    k, n = _counts(k, n)
    a = _alpha(alpha)
    if k == n:
        return 1.0
    if k == 0:
        return -math.expm1(math.log(a) / n)
    return float(betaincinv(k + 1, n - k, 1.0 - a))


def newcombe_diff_ci(
    k1: int, n1: int, k2: int, n2: int, alpha: float = 0.05
) -> Estimate:
    """Return the Newcombe hybrid-score interval for p1 - p2.

    Newcombe (1998b) method 10: with Wilson limits (l_i, u_i) of p_i,
    the interval is (d - sqrt((p1 - l1)^2 + (u2 - p2)^2),
    d + sqrt((u1 - p1)^2 + (p2 - l2)^2)), d = p1 - p2.

    Args:
        k1: Successes in sample 1.
        n1: Trials in sample 1.
        k2: Successes in sample 2.
        n2: Trials in sample 2.
        alpha: 1 - confidence level.

    Returns:
        p1 - p2 with its interval.

    Raises:
        ValueError: If a count pair is invalid or alpha is not in (0, 1).
    """
    k1, n1 = _counts(k1, n1)
    k2, n2 = _counts(k2, n2)
    return _newcombe(k1 / n1, n1, k2 / n2, n2, _z(_alpha(alpha)))


def replication_consistent(
    k_ours: int,
    n_ours: int,
    reported: float,
    n_paper: int,
    alpha: float = 0.05,
    decimals: int = 2,
) -> Consistency:
    """Check one reported rate against ours (experiments notes §12.1).

    A reported value v rounded to `decimals` places stands for the
    interval [v - h, v + h] with h = 0.5 10^-decimals, clipped to
    [0, 1]. The check is evaluated at p* = the point of that interval
    closest to p_ours (the nearer endpoint when p_ours lies outside it).
    Interior v: consistent iff the Newcombe CI of p_ours - p* (sample
    sizes n_ours, n_paper) contains 0. Boundary v (0 or 1): consistent
    iff our Clopper-Pearson CI contains p*, i.e. intersects the rounding
    interval; n_paper is not used. [novel reading: §12.1 also quotes
    ">= 199/200 (<= 1/200) at n = 200", which this CP rule does not
    produce; at n = 200 it accepts k >= 197 for 1.00 and k <= 3 for
    0.00.]

    Args:
        k_ours: Our successes.
        n_ours: Our trials.
        reported: The paper's rounded proportion.
        n_paper: The paper's sample size (70 when unknown, §12.1).
        alpha: 1 - confidence level.
        decimals: Decimal places the paper rounded to.

    Returns:
        The verdict with the interval it was based on.

    Raises:
        ValueError: If counts are invalid, reported is outside [0, 1] or
            not on the 10^-decimals grid, or alpha is not in (0, 1).
    """
    k, n = _counts(k_ours, n_ours)
    n_paper = _count(n_paper, "n_paper")
    if n_paper == 0:
        raise ValueError("n_paper must be >= 1")
    decimals = _count(decimals, "decimals")
    v = _unit_interval(reported, "reported")
    a = _alpha(alpha)
    scale = 10**decimals
    steps = round(v * scale)
    if abs(v * scale - steps) > REPORTED_GRID_TOL:
        raise ValueError(f"reported {v} has more than {decimals} decimals")
    half = 0.5 / scale
    lo_r, hi_r = max(0.0, v - half), min(1.0, v + half)
    p_ours = k / n
    p_star = min(max(p_ours, lo_r), hi_r)
    if steps in (0, scale):
        ci = clopper_pearson_ci(k, n, a)
        return Consistency(
            ci.contains(p_star), "clopper_pearson", p_ours, p_star, ci
        )
    ci = _newcombe(p_ours, n, p_star, n_paper, _z(a))
    return Consistency(ci.contains(0.0), "newcombe", p_ours, p_star, ci)


def log_p_binom_upper(x: int, n: int, rate: float) -> float:
    """Return log P(X >= x) for X ~ Binomial(n, rate).

    The exact one-sided p-value of H0 "event rate <= rate" (experiments
    notes §12.3). Below 1e-280 the tail is a log-sum-exp of the pmf
    terms, so deep tails do not underflow.

    Args:
        x: Observed events.
        n: Trials.
        rate: Null rate (e.g. the nominal alpha of a detector).

    Returns:
        Natural-log p-value (0 for x = 0, -inf if x > 0 at rate 0).

    Raises:
        ValueError: If x, n are not integers with 0 <= x <= n, n >= 1, or
            rate is outside [0, 1].
    """
    x, n = _counts(x, n)
    r = _unit_interval(rate, "rate")
    if x == 0 or r == 1.0:
        return 0.0
    if r == 0.0:
        return -math.inf
    sf = float(binom.sf(x - 1, n, r))
    if sf >= _SF_FLOOR:
        return math.log(sf)
    ks = np.arange(x, n + 1, dtype=np.float64)
    return float(logsumexp(binom.logpmf(ks, n, r)))


def _log_p_vector(log_p: Sequence[float] | np.ndarray) -> np.ndarray:
    arr = np.asarray(log_p, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError("log_p must be 1-D")
    if np.isnan(arr).any() or (arr > 0.0).any():
        raise ValueError("log_p entries must be log p-values <= 0, not NaN")
    return arr


def holm_adjust(log_p: Sequence[float] | np.ndarray) -> np.ndarray:
    """Return Holm step-down adjusted log p-values (Holm 1979).

    With p sorted ascending, p_adj(i) = min(1, max_{j <= i} (m - j + 1)
    p_(j)); H_i is rejected at family-wise level alpha iff
    p_adj(i) <= alpha.

    Args:
        log_p: Natural-log p-values of the m hypotheses of one family.

    Returns:
        Adjusted log p-values in input order.

    Raises:
        ValueError: If log_p is not 1-D or has NaN or positive entries.
    """
    lp = _log_p_vector(log_p)
    m = lp.size
    order = np.argsort(lp, kind="stable")
    mult = np.log(np.arange(m, 0, -1, dtype=np.float64))
    adj = np.minimum(np.maximum.accumulate(lp[order] + mult), 0.0)
    out = np.empty(m, dtype=np.float64)
    out[order] = adj
    return out


def holm_reject(
    log_p: Sequence[float] | np.ndarray, alpha: float = 0.05
) -> np.ndarray:
    """Return which hypotheses Holm's procedure rejects at level alpha.

    Args:
        log_p: Natural-log p-values of one family.
        alpha: Family-wise error rate.

    Returns:
        Boolean rejections in input order.

    Raises:
        ValueError: If log_p is invalid or alpha is not in (0, 1).
    """
    return holm_adjust(log_p) <= math.log(_alpha(alpha))


def _weights(values: np.ndarray, weights: np.ndarray) -> np.ndarray:
    w = np.asarray(weights, dtype=np.float64)
    if w.ndim != 2 or w.shape[1] != values.shape[0]:
        raise ValueError(
            f"weights must have shape (b, {values.shape[0]}), got {w.shape}"
        )
    return w


def weighted_mean(values: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Return the mean of `values` under each row of multiplicities.

    Args:
        values: Finite observations, shape (n,).
        weights: Nonnegative multiplicities, shape (b, n), positive row
            sums.

    Returns:
        Weighted means, shape (b,).

    Raises:
        ValueError: If values are not finite 1-D or shapes disagree.
    """
    x = np.asarray(values, dtype=np.float64)
    if x.ndim != 1 or not np.isfinite(x).all():
        raise ValueError("weighted_mean needs finite 1-D values")
    w = _weights(x, weights)
    return (w @ x) / w.sum(axis=1)


def weighted_median(values: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Return the median of `values` repeated by each row of weights.

    Equals np.median(np.repeat(values, row)) for integer rows: the mean
    of the expanded order statistics at 0-based ranks (N - 1) // 2 and
    N // 2, N = row sum. Values may be +inf.

    Args:
        values: Observations without NaN, shape (n,).
        weights: Nonnegative integer multiplicities, shape (b, n),
            positive row sums.

    Returns:
        Weighted medians, shape (b,).

    Raises:
        ValueError: If values are not 1-D without NaN or shapes disagree.
    """
    x = np.asarray(values, dtype=np.float64)
    if x.ndim != 1 or np.isnan(x).any():
        raise ValueError("weighted_median needs 1-D values without NaN")
    w = _weights(x, weights)
    order = np.argsort(x, kind="stable")
    xs = x[order]
    cum = np.cumsum(w[:, order], axis=1)
    total = cum[:, -1:]
    idx_lo = (cum <= (total - 1) // 2).sum(axis=1)
    idx_hi = (cum <= total // 2).sum(axis=1)
    lo, hi = xs[idx_lo], xs[idx_hi]
    return np.where(lo == hi, lo, (lo + hi) / 2.0)


def _sample(values: Sequence[float] | np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim not in (1, 2) or arr.shape[0] == 0:
        raise ValueError("values must be a non-empty (n,) or (n, d) array")
    if np.isnan(arr).any():
        raise ValueError("values contain NaN")
    return arr


def _cluster_index(
    clusters: Sequence[object] | np.ndarray | None, n: int
) -> tuple[np.ndarray, int]:
    if clusters is None:
        inv, g = np.arange(n), n
    else:
        labels = np.asarray(clusters)
        if labels.shape != (n,):
            raise ValueError(f"clusters must have shape ({n},)")
        _, inv = np.unique(labels, return_inverse=True)
        inv = inv.reshape(-1)
        g = int(inv.max()) + 1
    if g < 2:
        raise ValueError("bootstrap needs at least 2 resampling units")
    return inv, g


def _replicates(
    values: np.ndarray,
    stat: WeightedStat,
    clusters: Sequence[object] | np.ndarray | None,
    n_boot: int,
    rng: np.random.Generator,
) -> np.ndarray:
    n = values.shape[0]
    inv, g = _cluster_index(clusters, n)
    blk_units = max(1, _BLOCK_ELEMS // g)
    blk_obs = max(1, _BLOCK_ELEMS // n)
    out = np.empty(n_boot, dtype=np.float64)
    for start in range(0, n_boot, blk_units):
        b = min(blk_units, n_boot - start)
        draws = rng.integers(0, g, size=(b, g))
        flat = (draws + g * np.arange(b)[:, None]).ravel()
        counts = np.bincount(flat, minlength=b * g).reshape(b, g)
        for sub in range(0, b, blk_obs):
            w = counts[sub : sub + blk_obs][:, inv].astype(np.float64)
            reps = np.asarray(stat(values, w), dtype=np.float64)
            if reps.shape != (w.shape[0],):
                raise ValueError(
                    f"stat must return shape ({w.shape[0]},), got {reps.shape}"
                )
            out[start + sub : start + sub + w.shape[0]] = reps
    if np.isnan(out).any():
        raise ValueError("stat returned NaN on a bootstrap replicate")
    return out


def _percentile(reps: np.ndarray, alpha: float) -> tuple[float, float]:
    srt = np.sort(reps)
    b = srt.size
    i_lo = max(1, math.ceil(b * alpha / 2.0 - _FLOOR_EPS))
    i_hi = max(1, math.ceil(b * (1.0 - alpha / 2.0) - _FLOOR_EPS))
    return float(srt[i_lo - 1]), float(srt[i_hi - 1])


def _point(values: np.ndarray, stat: WeightedStat) -> float:
    est = np.asarray(stat(values, np.ones((1, values.shape[0]))))
    if est.shape != (1,) or np.isnan(est[0]):
        raise ValueError("stat must return one non-NaN value per row")
    return float(est[0])


def _n_boot(n_boot: int) -> int:
    b = _count(n_boot, "n_boot")
    if b == 0:
        raise ValueError("n_boot must be >= 1")
    return b


def bootstrap_ci(
    values: Sequence[float] | np.ndarray,
    stat: WeightedStat = weighted_mean,
    *,
    clusters: Sequence[object] | np.ndarray | None = None,
    n_boot: int = N_BOOT,
    alpha: float = 0.05,
    seed: int = 0,
) -> Estimate:
    """Return a percentile-bootstrap CI, optionally resampling clusters.

    Each replicate draws the units (observations, or whole clusters when
    `clusters` is given) with replacement and passes their multiplicities,
    expanded to observations, to `stat`. The interval is the inverted-CDF
    order statistics at alpha/2 and 1 - alpha/2 of the replicates.
    Singleton clusters reproduce the plain bootstrap draw for draw.

    Args:
        values: Observations, shape (n,) or (n, d).
        stat: Maps (values, weights of shape (b, n)) to shape (b,).
        clusters: Cluster label per observation (episode, prompt).
        n_boot: Replicates.
        alpha: 1 - confidence level.
        seed: Seed of the resampling generator.

    Returns:
        stat on the full sample with its interval.

    Raises:
        ValueError: If values are empty or NaN, fewer than 2 units
            exist, stat returns a wrong shape or NaN, or alpha is not in
            (0, 1).
    """
    x = _sample(values)
    a = _alpha(alpha)
    point = _point(x, stat)
    rng = np.random.default_rng(seed)
    reps = _replicates(x, stat, clusters, _n_boot(n_boot), rng)
    lo, hi = _percentile(reps, a)
    return Estimate(point, lo, hi)


def paired_bootstrap_diff_ci(
    a: Sequence[float] | np.ndarray,
    b: Sequence[float] | np.ndarray,
    stat: WeightedStat = weighted_mean,
    *,
    clusters: Sequence[object] | np.ndarray | None = None,
    n_boot: int = N_BOOT,
    alpha: float = 0.05,
    seed: int = 0,
) -> Estimate:
    """Return a percentile-bootstrap CI of stat(a) - stat(b) on pairs.

    a[i] and b[i] belong to the same unit (prompt, pair key); each
    replicate applies the same multiplicities to both arms.

    Args:
        a: Arm A per unit, shape (n,).
        b: Arm B per unit, shape (n,).
        stat: Weighted statistic applied to each arm.
        clusters: Cluster label per unit.
        n_boot: Replicates.
        alpha: 1 - confidence level.
        seed: Seed of the resampling generator.

    Returns:
        stat(a) - stat(b) with its interval.

    Raises:
        ValueError: If a and b differ in shape or are invalid samples.
    """
    xa, xb = _sample(a), _sample(b)
    if xa.ndim != 1 or xa.shape != xb.shape:
        raise ValueError("a and b must be 1-D arrays of equal length")

    def diff(v: np.ndarray, w: np.ndarray) -> np.ndarray:
        return stat(v[:, 0], w) - stat(v[:, 1], w)

    return bootstrap_ci(
        np.column_stack([xa, xb]),
        diff,
        clusters=clusters,
        n_boot=n_boot,
        alpha=alpha,
        seed=seed,
    )


def _log_positive(
    values: Sequence[float] | np.ndarray, name: str
) -> np.ndarray:
    arr = _scores(values, name)
    if not (np.isfinite(arr) & (arr > 0.0)).all():
        raise ValueError(f"{name} must be finite and > 0")
    return np.log(arr)


def _exp(est: Estimate) -> Estimate:
    return Estimate(math.exp(est.value), math.exp(est.lo), math.exp(est.hi))


def geomean_ci(
    values: Sequence[float] | np.ndarray,
    *,
    clusters: Sequence[object] | np.ndarray | None = None,
    n_boot: int = N_BOOT,
    alpha: float = 0.05,
    seed: int = 0,
) -> Estimate:
    """Return the geometric mean (e.g. of perplexities) with a CI.

    exp(mean log x) with the percentile bootstrap of mean log x mapped
    through exp (percentile intervals are transformation-equivariant).

    Args:
        values: Positive values (per-text perplexities).
        clusters: Cluster label per value.
        n_boot: Replicates.
        alpha: 1 - confidence level.
        seed: Seed of the resampling generator.

    Returns:
        Geometric mean with its interval.

    Raises:
        ValueError: If values are not finite and > 0.
    """
    logs = _log_positive(values, "values")
    est = bootstrap_ci(
        logs, clusters=clusters, n_boot=n_boot, alpha=alpha, seed=seed
    )
    return _exp(est)


def geomean_ratio_ci(
    a: Sequence[float] | np.ndarray,
    b: Sequence[float] | np.ndarray,
    *,
    paired: bool,
    clusters: Sequence[object] | np.ndarray | None = None,
    n_boot: int = N_BOOT,
    alpha: float = 0.05,
    seed: int = 0,
) -> Estimate:
    """Return gmean(a) / gmean(b) with a percentile-bootstrap CI.

    Paired: a[i], b[i] share a unit and the ratio is exp(mean(log a -
    log b)) resampled over units (or clusters). Unpaired: a and b are
    resampled independently.

    Args:
        a: Positive values of arm A (e.g. PPW perplexities).
        b: Positive values of arm B (e.g. unwatermarked).
        paired: Whether a and b are aligned per unit.
        clusters: Cluster label per unit (paired only).
        n_boot: Replicates.
        alpha: 1 - confidence level.
        seed: Seed of the resampling generator.

    Returns:
        Ratio of geometric means with its interval.

    Raises:
        ValueError: If values are not finite and > 0, paired arms differ
            in length, or clusters are given for unpaired arms.
    """
    la, lb = _log_positive(a, "a"), _log_positive(b, "b")
    if paired:
        if la.shape != lb.shape:
            raise ValueError("paired arms must have equal length")
        return _exp(
            bootstrap_ci(
                la - lb,
                clusters=clusters,
                n_boot=n_boot,
                alpha=alpha,
                seed=seed,
            )
        )
    if clusters is not None:
        raise ValueError("clusters apply to paired arms only")
    al = _alpha(alpha)
    b_reps = _n_boot(n_boot)
    rng = np.random.default_rng(seed)
    reps = _replicates(la, weighted_mean, None, b_reps, rng) - _replicates(
        lb, weighted_mean, None, b_reps, rng
    )
    lo, hi = _percentile(reps, al)
    return _exp(Estimate(float(la.mean() - lb.mean()), lo, hi))


def auroc(
    pos: Sequence[float] | np.ndarray, neg: Sequence[float] | np.ndarray
) -> float:
    """Return P(S_pos > S_neg) + P(S_pos = S_neg) / 2 (Mann-Whitney).

    U = R_pos - n_pos (n_pos + 1) / 2 with midranks R of the pooled
    scores; AUROC = U / (n_pos n_neg). Higher scores mean "positive".

    Args:
        pos: Scores of positives.
        neg: Scores of negatives.

    Returns:
        AUROC in [0, 1].

    Raises:
        ValueError: If either set is empty or has NaN.
    """
    p, q = _scores(pos, "pos"), _scores(neg, "neg")
    ranks = rankdata(np.concatenate([p, q]), method="average")
    u = ranks[: p.size].sum() - p.size * (p.size + 1) / 2.0
    return float(u / (p.size * q.size))


def threshold_at_fpr(
    calib_neg: Sequence[float] | np.ndarray, fpr: float
) -> float:
    """Return the lowest threshold with calibration FPR <= fpr.

    Flagging is `score > threshold`. With k = floor(fpr n) calibration
    false alarms allowed, the threshold is the (k + 1)-th largest
    calibration score (ties can only lower the realized FPR).

    Args:
        calib_neg: Negative (clean) calibration scores, disjoint from
            the test set.
        fpr: Target false-positive rate in (0, 1).

    Returns:
        The threshold (-inf if every score may be flagged).

    Raises:
        ValueError: If calib_neg is empty or NaN, or fpr not in (0, 1).
    """
    s = _scores(calib_neg, "calib_neg")
    f = float(fpr)
    if not 0.0 < f < 1.0:
        raise ValueError(f"fpr must be in (0, 1), got {fpr!r}")
    k = math.floor(f * s.size + _FLOOR_EPS)
    if k >= s.size:
        return -math.inf
    return float(np.sort(s)[::-1][k])


def tpr_at_fpr(
    pos: Sequence[float] | np.ndarray,
    neg: Sequence[float] | np.ndarray,
    calib_neg: Sequence[float] | np.ndarray,
    fpr: float,
) -> OperatingPoint:
    """Return TPR and test FPR at a threshold set on calibration negatives.

    Args:
        pos: Test positive scores.
        neg: Test negative scores.
        calib_neg: Calibration negative scores (never the test set).
        fpr: Target false-positive rate in (0, 1).

    Returns:
        The operating point (threshold, TPR, realized test FPR).

    Raises:
        ValueError: If a score set is empty or NaN, or fpr not in (0, 1).
    """
    p, q = _scores(pos, "pos"), _scores(neg, "neg")
    tau = threshold_at_fpr(calib_neg, fpr)
    return OperatingPoint(
        tau, float((p > tau).mean()), float((q > tau).mean()), p.size, q.size
    )


def g_mean_sq(tpr: float, tnr: float) -> float:
    """Return g-mean^2 = TPR x TNR (Guan et al., arXiv 2512.18311).

    Args:
        tpr: True-positive rate.
        tnr: True-negative rate (1 - FPR).

    Returns:
        TPR x TNR.

    Raises:
        ValueError: If a rate is outside [0, 1].
    """
    return _unit_interval(tpr, "tpr") * _unit_interval(tnr, "tnr")


def false_alarms_per_1000(
    n_alarms: int, n_turns: int, alpha: float = 0.05
) -> Estimate:
    """Return false alarms per 1,000 turns with a Wilson CI.

    Each turn is flagged or not, and turns are treated as independent;
    for episode-clustered CIs use bootstrap_ci on per-turn indicators
    with `clusters`.

    Args:
        n_alarms: Flagged clean turns.
        n_turns: Clean turns scored.
        alpha: 1 - confidence level.

    Returns:
        1000 x the false-alarm rate with its interval.

    Raises:
        ValueError: If counts are invalid or alpha is not in (0, 1).
    """
    w = wilson_ci(n_alarms, n_turns, alpha)
    return Estimate(1000.0 * w.value, 1000.0 * w.lo, 1000.0 * w.hi)


def distinct_n(texts: Sequence[str], n: int) -> float:
    """Return pooled distinct-n over whitespace words (Li et al. 2016).

    Distinct word n-grams over all texts (n-grams never cross a text
    boundary) divided by the total number of words, as in Li et al.'s
    "number of distinct unigrams and bigrams divided by total number of
    generated words".

    Args:
        texts: Generated texts.
        n: n-gram order (>= 1).

    Returns:
        Distinct-n ratio.

    Raises:
        ValueError: If n < 1 or the texts contain no words.
    """
    order = _count(n, "n")
    if order == 0:
        raise ValueError("n must be >= 1")
    if isinstance(texts, str):
        raise ValueError("texts must be a sequence of strings, not a str")
    grams: set[tuple[str, ...]] = set()
    total = 0
    for text in texts:
        words = text.split()
        total += len(words)
        grams.update(
            tuple(words[i : i + order]) for i in range(len(words) - order + 1)
        )
    if total == 0:
        raise ValueError("texts contain no words")
    return len(grams) / total


def _probs(p: Sequence[float] | np.ndarray) -> np.ndarray:
    arr = np.asarray(p, dtype=np.float64)
    if arr.ndim == 0 or arr.shape[-1] == 0:
        raise ValueError("p must have a non-empty last (vocabulary) axis")
    if not np.isfinite(arr).all() or (arr < 0.0).any():
        raise ValueError("p must be finite and nonnegative")
    if (np.abs(arr.sum(axis=-1) - 1.0) > PROB_SUM_TOL).any():
        raise ValueError(f"p must sum to 1 within {PROB_SUM_TOL}")
    return arr


def _scalar_or_array(x: np.ndarray) -> float | np.ndarray:
    return float(x) if x.ndim == 0 else x


def token_entropy(
    p: Sequence[float] | np.ndarray, *, bits: bool = False
) -> float | np.ndarray:
    """Return the Shannon entropy H(p) over the last axis.

    Args:
        p: Next-token distributions, shape (..., V).
        bits: Return bits instead of nats.

    Returns:
        H per distribution (float for a single distribution).

    Raises:
        ValueError: If p has negative or non-finite entries or a sum off
            1 by more than PROB_SUM_TOL.
    """
    arr = _probs(p)
    h = -xlogy(arr, arr).sum(axis=-1)
    return _scalar_or_array(h / _LN2 if bits else h)


def evidence_per_token(
    p: Sequence[float] | np.ndarray, *, bits: bool = False
) -> float | np.ndarray:
    """Return d(p) = H(p) - 1 + sum_x p(x)^2 over the last axis.

    The expected PPW log-likelihood ratio -a E - log p of the winning
    token under the exponential race with a matched scorer (scaling
    notes §3.1): sum_x p(x) (p(x) - 1 - log p(x)). 0 for a one-hot p.

    Args:
        p: Next-token distributions, shape (..., V).
        bits: Return bits instead of nats.

    Returns:
        d per distribution (float for a single distribution).

    Raises:
        ValueError: If p has negative or non-finite entries or a sum off
            1 by more than PROB_SUM_TOL.
    """
    arr = _probs(p)
    d = -xlogy(arr, arr).sum(axis=-1) - 1.0 + np.square(arr).sum(axis=-1)
    return _scalar_or_array(d / _LN2 if bits else d)


def tokens_to_detect(
    lengths: Sequence[int] | np.ndarray,
    accepted: np.ndarray,
    *,
    stable: bool = False,
) -> np.ndarray:
    """Return per-trial tokens-to-detect on a grid of prefix lengths.

    n_first = the smallest grid length at which the decision is accepted
    (MarkMyWords "size"); with `stable`, n_stable = the smallest length
    from which it is accepted at every longer grid length [novel,
    scaling notes §5.2]. Never: +inf. A metric on watermarked text only;
    null FPR is always per fixed length.

    Args:
        lengths: Strictly increasing prefix lengths, shape (L,).
        accepted: Decision per trial and length, shape (n_trials, L).
        stable: Return n_stable instead of n_first.

    Returns:
        Float array of shape (n_trials,) (grid lengths or inf).

    Raises:
        ValueError: If lengths are not strictly increasing positive
            integers or shapes disagree.
    """
    grid = np.asarray(lengths)
    if grid.ndim != 1 or grid.size == 0:
        raise ValueError("lengths must be a non-empty 1-D array")
    if not np.issubdtype(grid.dtype, np.integer) or grid[0] < 1:
        raise ValueError("lengths must be positive integers")
    if (np.diff(grid) <= 0).any():
        raise ValueError("lengths must be strictly increasing")
    acc = np.asarray(accepted)
    if acc.dtype != np.bool_ or acc.ndim != 2 or acc.shape[1] != grid.size:
        raise ValueError(f"accepted must be bool of shape (n, {grid.size})")
    if stable:
        acc = np.flip(np.logical_and.accumulate(np.flip(acc, 1), axis=1), 1)
    first = acc.argmax(axis=1)
    return np.where(acc.any(axis=1), grid[first].astype(np.float64), np.inf)


def summarize_tokens_to_detect(
    n_first: Sequence[float] | np.ndarray,
    *,
    clusters: Sequence[object] | np.ndarray | None = None,
    n_boot: int = N_BOOT,
    alpha: float = 0.05,
    seed: int = 0,
) -> TokensToDetect:
    """Return the median tokens-to-detect with a bootstrap CI.

    Args:
        n_first: Per-trial values from tokens_to_detect (inf = never).
        clusters: Cluster label per trial (e.g. prompt).
        n_boot: Replicates.
        alpha: 1 - confidence level.
        seed: Seed of the resampling generator.

    Returns:
        Median with its CI, the never-accepted fraction and n.

    Raises:
        ValueError: If values are NaN, nonpositive or -inf.
    """
    x = _scores(n_first, "n_first")
    if (x <= 0.0).any():
        raise ValueError("n_first must be > 0 (inf for never)")
    med = bootstrap_ci(
        x,
        weighted_median,
        clusters=clusters,
        n_boot=n_boot,
        alpha=alpha,
        seed=seed,
    )
    return TokensToDetect(med, float(np.isinf(x).mean()), int(x.size))
