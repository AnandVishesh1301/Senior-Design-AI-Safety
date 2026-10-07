"""Paired arm contrasts, ratio bootstrap and power for MAS campaigns.

The episode (or pair key) is the unit. Wilson intervals, percentile and
cluster bootstrap and Holm come from `evalstats`; this module adds the
paired standard errors and the sample-size formula of Miller, "Adding
Error Bars to Evals", arXiv 2411.00640: eq. 7 (paired SE), eq. 8 (paired
clustered SE), eqs. 5-6 (normal CI and z) and eq. 9 (sample size).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from statistics import NormalDist

import numpy as np

from senior_design_ai_safety import evalstats
from senior_design_ai_safety.evalstats import Estimate


@dataclass(frozen=True)
class PairedContrast:
    """Arm A minus arm B on matched pair keys.

    Attributes:
        n: Matched pair keys.
        n_clusters: Clusters behind the SE (n when unclustered).
        mean_a: Mean of arm A.
        mean_b: Mean of arm B.
        diff: mean_a - mean_b.
        se: Paired SE (Miller eq. 7) or paired clustered SE (eq. 8).
        lo: diff - z_{alpha/2} se.
        hi: diff + z_{alpha/2} se.
        z: diff / se; None when se is 0.
        p_value: Two-sided normal p-value; None when se is 0.
        corr: Pearson correlation of the arms (Miller Table 5); None if
            either arm is constant.
    """

    n: int
    n_clusters: int
    mean_a: float
    mean_b: float
    diff: float
    se: float
    lo: float
    hi: float
    z: float | None
    p_value: float | None
    corr: float | None


def _normal_quantile(alpha: float) -> float:
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must be in (0, 1), got {alpha!r}")
    return NormalDist().inv_cdf(1.0 - alpha / 2.0)


def paired_se(diffs: Sequence[float] | np.ndarray) -> float:
    """Return sqrt(Var(d) / n) with the n - 1 variance (Miller eq. 7).

    Raises:
        ValueError: If fewer than 2 differences are given.
    """
    d = np.asarray(diffs, dtype=np.float64)
    if d.ndim != 1 or d.size < 2:
        raise ValueError("paired_se needs at least 2 differences")
    return float(math.sqrt(d.var(ddof=1) / d.size))


def paired_clustered_se(
    diffs: Sequence[float] | np.ndarray, clusters: Sequence[object]
) -> float:
    """Return (1/n) [sum_c sum_i sum_j u_ic u_jc]^(1/2) (Miller eq. 8).

    u = d - mean(d); the double sum within a cluster equals the squared
    cluster sum of u.

    Raises:
        ValueError: If shapes differ or fewer than 2 clusters exist.
    """
    d = np.asarray(diffs, dtype=np.float64)
    labels = np.asarray(clusters)
    if d.ndim != 1 or labels.shape != d.shape:
        raise ValueError("diffs and clusters must be 1-D of equal length")
    _, inv = np.unique(labels, return_inverse=True)
    if inv.max(initial=-1) < 1:
        raise ValueError("paired_clustered_se needs at least 2 clusters")
    sums = np.bincount(inv.reshape(-1), weights=d - d.mean())
    return float(math.sqrt(float((sums**2).sum())) / d.size)


def paired_contrast(
    a: Mapping[str, float],
    b: Mapping[str, float],
    *,
    clusters: Mapping[str, str] | None = None,
    alpha: float = 0.05,
) -> PairedContrast:
    """Compare two arms on identical pair keys (Miller eqs. 5-8).

    Args:
        a: Pair key -> metric of arm A.
        b: Pair key -> metric of arm B.
        clusters: Pair key -> scenario instance; uses eq. 8 when given.
        alpha: 1 - confidence level.

    Returns:
        The contrast.

    Raises:
        ValueError: If the arms cover different pair keys, fewer than 2
            pairs exist, a cluster label is missing or a value is not
            finite.
    """
    if set(a) != set(b):
        missing = sorted(set(a) ^ set(b))
        raise ValueError(f"arms differ in pair keys: {missing[:5]}")
    keys = sorted(a)
    if len(keys) < 2:
        raise ValueError("a paired contrast needs at least 2 pair keys")
    xa = np.array([a[k] for k in keys], dtype=np.float64)
    xb = np.array([b[k] for k in keys], dtype=np.float64)
    if not (np.isfinite(xa).all() and np.isfinite(xb).all()):
        raise ValueError("paired values must be finite")
    d = xa - xb
    if clusters is None:
        se, n_clusters = paired_se(d), len(keys)
    else:
        lost = [k for k in keys if k not in clusters]
        if lost:
            raise ValueError(f"pair keys without a cluster: {lost[:5]}")
        labels = [clusters[k] for k in keys]
        se, n_clusters = paired_clustered_se(d, labels), len(set(labels))
    diff = float(d.mean())
    half = _normal_quantile(alpha) * se
    z = p = None
    if se > 0.0:
        z = diff / se
        p = math.erfc(abs(z) / math.sqrt(2.0))
    corr = None
    if xa.std() > 0.0 and xb.std() > 0.0:
        corr = float(np.corrcoef(xa, xb)[0, 1])
    return PairedContrast(
        n=len(keys),
        n_clusters=n_clusters,
        mean_a=float(xa.mean()),
        mean_b=float(xb.mean()),
        diff=diff,
        se=se,
        lo=diff - half,
        hi=diff + half,
        z=z,
        p_value=p,
        corr=corr,
    )


def ratio_ci(
    num: Sequence[float] | np.ndarray,
    den: Sequence[float] | np.ndarray,
    *,
    n_boot: int = evalstats.N_BOOT,
    alpha: float = 0.05,
    seed: int = 0,
) -> Estimate:
    """Return sum(num) / sum(den) with a unit-resampling bootstrap CI.

    One entry per unit (episode); units are resampled whole, so the CI is
    clustered by episode (R_t, per-hop transmission, per-envelope rates).

    Raises:
        ValueError: If lengths differ, a denominator is not > 0 or fewer
            than 2 units are given.
    """
    x = np.column_stack(
        [np.asarray(num, dtype=np.float64), np.asarray(den, dtype=np.float64)]
    )
    if not (x[:, 1] > 0).all():
        raise ValueError("ratio_ci needs every denominator > 0")

    def ratio(v: np.ndarray, w: np.ndarray) -> np.ndarray:
        return (w @ v[:, 0]) / (w @ v[:, 1])

    return evalstats.bootstrap_ci(
        x, ratio, n_boot=n_boot, alpha=alpha, seed=seed
    )


def power_n(
    delta: float,
    omega2: float,
    *,
    sigma2_a: float = 0.0,
    sigma2_b: float = 0.0,
    k_a: int = 1,
    k_b: int = 1,
    alpha: float = 0.05,
    beta: float = 0.2,
) -> float:
    """Return pair keys needed to detect `delta` (Miller eq. 9).

    n = (z_{alpha/2} + z_beta)^2 (omega2 + sigma2_a/k_a + sigma2_b/k_b)
    / delta^2, with z_p the (1 - p) normal quantile.

    Args:
        delta: Minimum detectable effect.
        omega2: Var(x_A) + Var(x_B) - 2 Cov(x_A, x_B) of pair means.
        sigma2_a: Mean conditional variance of arm A.
        sigma2_b: Mean conditional variance of arm B.
        k_a: Resamples per pair key in arm A.
        k_b: Resamples per pair key in arm B.
        alpha: Type I error rate.
        beta: Type II error rate.

    Returns:
        The required number of pair keys (not rounded).

    Raises:
        ValueError: On non-positive delta or resamples, or negative
            variances.
    """
    if delta <= 0 or k_a < 1 or k_b < 1:
        raise ValueError("delta must be > 0 and k_a, k_b >= 1")
    if min(omega2, sigma2_a, sigma2_b) < 0:
        raise ValueError("variances must be >= 0")
    if not 0.0 < beta < 1.0:
        raise ValueError(f"beta must be in (0, 1), got {beta!r}")
    z = _normal_quantile(alpha) + NormalDist().inv_cdf(1.0 - beta)
    var = omega2 + sigma2_a / k_a + sigma2_b / k_b
    return z * z * var / (delta * delta)
