"""Null tails of the PPW verifier statistics as float64 log p-values.

Text-only Gamma tail, clipped-likelihood (LR) and race-match Chernoff
bounds, dual and Bonferroni corrections, and multiscale scan windows
(PPW core spec §6, §9.1). Each p-value function takes the per-slot null
parameters of the tested slots and their summed statistic, so it applies
unchanged to any subset of slots (e.g. the chunks a record-confusion
competitor does not share, §7.4).
"""

from __future__ import annotations

import math
import operator
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from fractions import Fraction

import numpy as np
from scipy.special import expit, gammainc, gammaln, logsumexp

P_HAT_FLOOR = 1e-12
LR_CLIP = 8.0
MATCH_TOP = 64
MATCH_CAP = 0.9
PROB_ROUNDING_TOL = 1e-6

_LOG2 = math.log(2.0)
_LAMBDA_CAP = 1e12
_LAMBDA_RTOL = 1e-12
_MAX_ITER = 200
_MATCH_MAX_RTOL = 1e-12


def _count(value: int, name: str) -> int:
    try:
        n = operator.index(value)
    except TypeError as err:
        raise ValueError(f"{name} must be an integer, got {value!r}") from err
    if n < 0:
        raise ValueError(f"{name} must be >= 0, got {n}")
    return n


def _scalar(value: float, name: str) -> float:
    x = float(value)
    if math.isnan(x):
        raise ValueError(f"{name} is NaN")
    return x


def _log_p(value: float, name: str) -> float:
    x = _scalar(value, name)
    if x > 0.0:
        raise ValueError(f"{name} must be a log p-value <= 0, got {x}")
    return x


def _vector(values: np.ndarray, name: str) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be 1-D, got shape {arr.shape}")
    if np.isnan(arr).any():
        raise ValueError(f"{name} contains NaN")
    return arr


def _chernoff_min(
    derivs: Callable[[float], tuple[float, float]],
    f: Callable[[float], float],
) -> float:
    """Return min(0, min_{lam >= 0} f) for convex f with f(0)=0, f'(0)<0.

    Bracket doubling from 1 (cap 1e12), then safeguarded Newton on f'
    with bisection fallback to |d lam| <= 1e-12 (1 + lam). Any lam gives
    a valid bound, so the cap and the iteration limit only cost
    tightness.
    """
    lo, hi = 0.0, 1.0
    g_hi, _ = derivs(hi)
    while g_hi <= 0.0 and hi < _LAMBDA_CAP:
        lo, hi = hi, min(2.0 * hi, _LAMBDA_CAP)
        g_hi, _ = derivs(hi)
    lam = hi
    if g_hi > 0.0:
        lam = 0.5 * (lo + hi)
        for _ in range(_MAX_ITER):
            g, gp = derivs(lam)
            if g == 0.0:
                break
            if g < 0.0:
                lo = lam
            else:
                hi = lam
            nxt = lam - g / gp if gp > 0.0 else math.nan
            if not lo < nxt < hi:
                nxt = 0.5 * (lo + hi)
            done = abs(nxt - lam) <= _LAMBDA_RTOL * (1.0 + lam)
            lam = nxt
            if done:
                break
    val = f(lam)
    if math.isnan(val):
        raise FloatingPointError(f"Chernoff objective is NaN at lam={lam}")
    return min(0.0, val)


def log_gamma_sf_int(y: float, n: int) -> float:
    """Return log P(Gamma(n, 1) >= y), the text-only p-value (§6.1).

    Uses P(Gamma(n,1) >= y) = P(Poisson(y) <= n-1), summed with
    logsumexp, so deep tails do not underflow.

    Args:
        y: Text-only score, sum of -log1p(-u_t) over the tested slots.
        n: Number of tested slots.

    Returns:
        log p in [-inf, 0]; 0.0 when n == 0 or y <= 0.

    Raises:
        ValueError: If n is not a nonnegative integer, y is NaN, or
            y > 0 with n == 0 (no slots cannot score).
    """
    n = _count(n, "n")
    y = _scalar(y, "y")
    if n == 0:
        if y > 0.0:
            raise ValueError(f"y={y} > 0 with n=0 slots")
        return 0.0
    if y <= 0.0:
        return 0.0
    if math.isinf(y):
        return -math.inf
    k = np.arange(n, dtype=np.float64)
    lse = float(logsumexp(k * math.log(y) - gammaln(k + 1.0)))
    return min(0.0, lse - y)


def text_scores(u: np.ndarray) -> np.ndarray:
    """Return per-slot text-only scores -log1p(-u) (§6.1).

    Args:
        u: Keyed uniforms of the observed tokens, in [0, 1).

    Returns:
        Scores with the shape of `u`.

    Raises:
        ValueError: If any u is NaN or outside [0, 1).
    """
    arr = np.asarray(u, dtype=np.float64)
    if np.isnan(arr).any() or (arr < 0.0).any() or (arr >= 1.0).any():
        raise ValueError("u must lie in [0, 1)")
    return -np.log1p(-arr)


def lr_coefficients(p_hat: np.ndarray) -> np.ndarray:
    """Return a_t = 1/p_hat_t - 1 with p_hat clipped to [1e-12, 1] (§6.2).

    Args:
        p_hat: Scoring-LM probabilities of the observed tokens.

    Returns:
        LR coefficients in [0, 1e12 - 1], shape of `p_hat`.

    Raises:
        ValueError: If any p_hat is NaN, negative, or above 1 by more
            than float rounding (1e-6).
    """
    p = np.asarray(p_hat, dtype=np.float64)
    if (
        np.isnan(p).any()
        or (p < 0.0).any()
        or (p > 1.0 + PROB_ROUNDING_TOL).any()
    ):
        raise ValueError("p_hat must lie in [0, 1]")
    return 1.0 / np.clip(p, P_HAT_FLOOR, 1.0) - 1.0


def lr_scores(a: np.ndarray, e: np.ndarray, B: float = LR_CLIP) -> np.ndarray:
    """Return per-slot clipped LR scores min(a_t E_t, B) (§6.2).

    Args:
        a: LR coefficients (`lr_coefficients`); +inf allowed.
        e: E_t = -log u_t(x_t), broadcastable against `a`.
        B: Clip level.

    Returns:
        Scores in [0, B].

    Raises:
        ValueError: If inputs are negative or NaN, or a score is
            undefined (a = inf with E = 0).
    """
    a_arr = np.asarray(a, dtype=np.float64)
    e_arr = np.asarray(e, dtype=np.float64)
    if (a_arr < 0.0).any() or (e_arr < 0.0).any():
        raise ValueError("a and e must be >= 0")
    with np.errstate(invalid="ignore"):
        out = np.minimum(a_arr * e_arr, B)
    if np.isnan(out).any():
        raise ValueError("undefined LR score (NaN input or inf * 0)")
    return out


def _lr_moments(
    lam: float, log_a: np.ndarray, inv_a: np.ndarray, B: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-slot log m_t, tilted mean and variance of min(aE, B) at lam > 0.

    Uses m_t = (1 + r lam a) / (1 + lam a) with r = exp(-(lam + 1/a) B),
    evaluated through log(lam a) so no product overflows; the tilted
    moments use the regularized incomplete gamma P(k, c), c = -log r.
    """
    c = (lam + inv_a) * B
    x = math.log(lam) + log_a
    y = x - c
    sp_x = np.logaddexp(0.0, x)
    sp_y = np.logaddexp(0.0, y)
    log_m = sp_y - sp_x
    mu = np.exp(log_a + np.log(-np.expm1(-c)) - sp_x - sp_y) + B * expit(y)
    with np.errstate(divide="ignore"):
        log_p3 = np.log(gammainc(3.0, c))
    ex2 = np.exp(_LOG2 + 2.0 * log_a + log_p3 - 2.0 * sp_x - sp_y) + (
        B * B * np.exp(sp_x - sp_y - c)
    )
    return log_m, mu, np.maximum(ex2 - mu * mu, 0.0)


def _check_lr_inputs(a: np.ndarray, B: float) -> np.ndarray:
    arr = _vector(a, "a")
    if (arr < 0.0).any():
        raise ValueError("a must be >= 0")
    if not (math.isfinite(B) and B > 0.0):
        raise ValueError(f"B must be finite and > 0, got {B}")
    return arr


def lr_log_mgf(lam: float, a: np.ndarray, B: float = LR_CLIP) -> np.ndarray:
    """Return per-slot log m_t(lam) = log E0[exp(-lam min(a_t E, B))].

    Equals D:L92-93, m_t = (1 - r_t) / (1 + lam a_t) + r_t. Limits:
    a_t = 0 gives 0, a_t = inf gives -lam B.

    Args:
        lam: Chernoff parameter, >= 0.
        a: LR coefficients; +inf allowed.
        B: Clip level.

    Returns:
        log m_t per slot.

    Raises:
        ValueError: If lam < 0, a is invalid, or B is not finite > 0.
    """
    lam = _scalar(lam, "lam")
    arr = _check_lr_inputs(a, B)
    if lam < 0.0:
        raise ValueError(f"lam must be >= 0, got {lam}")
    out = np.where(np.isinf(arr), -lam * B, 0.0)
    fin = (arr > 0.0) & np.isfinite(arr)
    if lam > 0.0 and fin.any():
        with np.errstate(over="ignore"):
            inv_a = 1.0 / arr[fin]
        out[fin] = _lr_moments(lam, np.log(arr[fin]), inv_a, B)[0]
    return out


def log_p_lr(z: float, a: np.ndarray, B: float = LR_CLIP) -> float:
    """Return the Chernoff bound on log P0(Z <= z), Z = sum min(a_t E_t, B).

    Implements D:L94-97 with the §6.2 solver: 0 at or above the null
    mean, -inf when z is at or below the smallest attainable Z (0, or
    B per a_t = inf slot) and some slot can go below it, otherwise the
    convex 1-D minimum of lam z + sum_t log m_t(lam). Slots with
    a_t = 0 carry no evidence and are skipped.

    Args:
        z: Observed clipped LR statistic on the tested slots.
        a: LR coefficients of the tested slots; +inf allowed.
        B: Clip level.

    Returns:
        log p in [-inf, 0], nondecreasing in z.

    Raises:
        ValueError: If z is NaN or negative, a has NaN or negative
            entries, or B is not finite > 0.
    """
    z = _scalar(z, "z")
    if z < 0.0:
        raise ValueError(f"z must be >= 0, got {z}")
    arr = _check_lr_inputs(a, B)
    floor = B * int(np.isinf(arr).sum())
    fin = arr[(arr > 0.0) & np.isfinite(arr)]
    with np.errstate(over="ignore"):
        inv_a = 1.0 / fin
    null_mean = float(np.sum(fin * -np.expm1(-B * inv_a))) + floor
    if z >= null_mean:
        return 0.0
    if z <= floor:
        return -math.inf
    log_a = np.log(fin)

    def derivs(lam: float) -> tuple[float, float]:
        _, mu, var = _lr_moments(lam, log_a, inv_a, B)
        return z - floor - float(mu.sum()), float(var.sum())

    def f(lam: float) -> float:
        log_m = _lr_moments(lam, log_a, inv_a, B)[0]
        return lam * (z - floor) + float(log_m.sum())

    return _chernoff_min(derivs, f)


@dataclass(frozen=True)
class MatchCandidates:
    """Race-match candidate set C_t of one slot (§6.3).

    Attributes:
        ids: Candidate token ids, strictly ascending.
        q: Scoring probabilities renormalized on `ids`, all > 0.
        obs: Index of the observed token in `ids`.
        pi: q[obs], the null probability that the observed token wins.
    """

    ids: np.ndarray
    q: np.ndarray
    obs: int
    pi: float


def top_candidates(
    p_hat: np.ndarray, k: int = MATCH_TOP
) -> tuple[np.ndarray, np.ndarray]:
    """Return the k most probable token ids and their probabilities.

    Ties at the k-th value go to the lowest token ids.

    Args:
        p_hat: Scoring distribution over the vocabulary.
        k: Number of candidates.

    Returns:
        (ids ascending int64, probabilities); all ids if V <= k.

    Raises:
        ValueError: If p_hat is not 1-D or has NaN or negative entries,
            or k < 1.
    """
    p = _vector(p_hat, "p_hat")
    if (p < 0.0).any():
        raise ValueError("p_hat must be >= 0")
    k = _count(k, "k")
    if k < 1:
        raise ValueError("k must be >= 1")
    if p.size <= k:
        ids = np.arange(p.size, dtype=np.int64)
    else:
        kth = np.partition(p, p.size - k)[p.size - k]
        above = np.flatnonzero(p > kth)
        ties = np.flatnonzero(p == kth)[: k - above.size]
        ids = np.sort(np.concatenate([above, ties])).astype(np.int64)
    return ids, p[ids]


def match_candidates(
    top_ids: np.ndarray, top_p: np.ndarray, x_obs: int, p_obs: float
) -> MatchCandidates:
    """Build C_t = top-k(p_hat) U {x_t}, deduplicated and renormalized.

    Zero-probability candidates other than x_t cannot win and are
    dropped; p_hat(x_t) is floored at 1e-12 (the §6.2 clip).

    Args:
        top_ids: Top-k token ids of the scoring distribution.
        top_p: Their probabilities.
        x_obs: Observed token id.
        p_obs: Scoring probability of x_obs; must agree with `top_p`
            when x_obs is among `top_ids`.

    Returns:
        The candidate set with q and pi_t = q(x_t).

    Raises:
        ValueError: If ids repeat, shapes differ, probabilities are
            outside [0, 1], or p_obs disagrees with `top_p`.
    """
    ids = np.asarray(top_ids, dtype=np.int64)
    p = _vector(top_p, "top_p")
    if ids.shape != p.shape:
        raise ValueError(f"shape mismatch {ids.shape} vs {p.shape}")
    if np.unique(ids).size != ids.size:
        raise ValueError("top_ids contain duplicates")
    p_obs = _scalar(p_obs, "p_obs")
    if (
        (p < 0.0).any()
        or (p > 1.0 + PROB_ROUNDING_TOL).any()
        or not 0.0 <= p_obs <= 1.0 + PROB_ROUNDING_TOL
    ):
        raise ValueError("probabilities must lie in [0, 1]")
    hit = np.flatnonzero(ids == x_obs)
    if hit.size:
        if not math.isclose(p[hit[0]], p_obs, rel_tol=PROB_ROUNDING_TOL):
            raise ValueError(
                f"p_obs={p_obs} disagrees with top_p={p[hit[0]]} for "
                f"token {x_obs}"
            )
    else:
        ids = np.append(ids, np.int64(x_obs))
        p = np.append(p, p_obs)
    is_obs = ids == x_obs
    keep = (p > 0.0) | is_obs
    ids, p, is_obs = ids[keep], p[keep], is_obs[keep]
    p = np.where(is_obs, np.maximum(p, P_HAT_FLOOR), p)
    order = np.argsort(ids)
    ids, p, is_obs = ids[order], p[order], is_obs[order]
    q = p / p.sum()
    obs = int(np.flatnonzero(is_obs)[0])
    return MatchCandidates(ids=ids, q=q, obs=obs, pi=float(q[obs]))


def match_weights(pi: np.ndarray, cap: float = MATCH_CAP) -> np.ndarray:
    """Return w_t = max(0, logit(cap) - logit(pi_t)) (D:L103).

    Args:
        pi: Null match probabilities q_t(x_t), in (0, 1].
        cap: Probability at and above which a match carries no weight.

    Returns:
        Weights >= 0, shape of `pi`.

    Raises:
        ValueError: If pi is outside (0, 1] or cap outside (0, 1).
    """
    p = np.asarray(pi, dtype=np.float64)
    if np.isnan(p).any() or (p <= 0.0).any() or (p > 1.0).any():
        raise ValueError("pi must lie in (0, 1]")
    if not 0.0 < cap < 1.0:
        raise ValueError(f"cap must lie in (0, 1), got {cap}")
    with np.errstate(divide="ignore"):
        logit_pi = np.log(p) - np.log1p(-p)
    return np.maximum(0.0, math.log(cap) - math.log1p(-cap) - logit_pi)


def match_indicator(
    q: np.ndarray, cand: np.ndarray, x_obs: int, u: np.ndarray
) -> np.ndarray:
    """Return M_t per hypothesis: does x_obs win the race over C_t?

    The winner is argmax_c log u_c / q_c (§6.3; the same argmax as the
    sampler's Gumbel form log q_c - log(-log u_c)); ties go to the
    lowest token id.

    Args:
        q: Renormalized candidate probabilities, all > 0, shape (C,).
        cand: Candidate token ids, unique, shape (C,).
        x_obs: Observed token id, one of `cand`.
        u: Uniforms in (0, 1), shape (..., C) (e.g. (H, C) for H
            hypotheses), columns aligned with `cand`.

    Returns:
        Boolean array of shape u.shape[:-1].

    Raises:
        ValueError: If shapes disagree, q is not positive, cand repeats
            or lacks x_obs, or u is outside (0, 1).
    """
    q_arr = _vector(q, "q")
    ids = np.asarray(cand, dtype=np.int64)
    uu = np.asarray(u, dtype=np.float64)
    if ids.shape != q_arr.shape or uu.ndim < 1 or uu.shape[-1] != q_arr.size:
        raise ValueError(
            f"shapes q={q_arr.shape}, cand={ids.shape}, u={uu.shape} differ"
        )
    if not (q_arr > 0.0).all():
        raise ValueError("q must be > 0")
    if not (ids == x_obs).any():
        raise ValueError(f"x_obs={x_obs} is not a candidate")
    if not (np.diff(ids) > 0).all():
        order = np.argsort(ids)
        ids, q_arr, uu = ids[order], q_arr[order], uu[..., order]
        if not (np.diff(ids) > 0).all():
            raise ValueError("cand contains duplicates")
    if not (uu.min() > 0.0 and uu.max() < 1.0):
        raise ValueError("u must lie in (0, 1)")
    scores = np.log(uu)
    np.divide(scores, q_arr, out=scores)
    return ids[np.argmax(scores, axis=-1)] == x_obs


def log_p_match(s: float, pi: np.ndarray, w: np.ndarray) -> float:
    """Return the Chernoff bound on log P0(S >= s), S = sum w_t M_t.

    M_t ~ Bernoulli(pi_t) under H0 (D:L107-108). The objective
    -lam s + sum_t log(1 - pi_t + pi_t e^{lam w_t}) is evaluated as
    lam (W_max - s) + sum_t [log pi_t + softplus(log1p(-pi_t)
    - lam w_t - log pi_t)], never forming e^{lam w}. Returns 0 at or
    below the null mean, the exact sum_t log pi_t when s exceeds
    W_max - min_t w_t by more than the rounding tolerance (1e-12
    relative; no single miss reaches s), and -inf above W_max. Inside
    that tolerance, s is lowered to W_max - min_t w_t (conservative).
    Slots with w_t = 0 are skipped.

    Args:
        s: Observed weighted match score on the tested slots.
        pi: Null match probabilities of the tested slots, in (0, 1].
        w: Match weights of the tested slots, finite and >= 0.

    Returns:
        log p in [-inf, 0], nonincreasing in s.

    Raises:
        ValueError: If shapes differ, s is NaN or negative, pi is
            outside (0, 1], or w is negative or not finite.
    """
    s = _scalar(s, "s")
    if s < 0.0:
        raise ValueError(f"s must be >= 0, got {s}")
    p = _vector(pi, "pi")
    ww = _vector(w, "w")
    if p.shape != ww.shape:
        raise ValueError(f"shape mismatch {p.shape} vs {ww.shape}")
    if (p <= 0.0).any() or (p > 1.0).any():
        raise ValueError("pi must lie in (0, 1]")
    if (ww < 0.0).any() or not np.isfinite(ww).all():
        raise ValueError("w must be finite and >= 0")
    keep = ww > 0.0
    p, ww = p[keep], ww[keep]
    w_max = float(ww.sum())
    if s <= float(np.dot(p, ww)):
        return 0.0
    tol = _MATCH_MAX_RTOL * max(1.0, w_max)
    if s > w_max + tol:
        return -math.inf
    log_pi = np.log(p)
    gap = w_max - s
    w_min = float(ww.min()) if ww.size else math.inf
    if gap < w_min - tol:
        return float(log_pi.sum())
    gap = max(gap, w_min)
    with np.errstate(divide="ignore"):
        log_1m = np.log1p(-p)

    def derivs(lam: float) -> tuple[float, float]:
        v = log_1m - lam * ww - log_pi
        miss = expit(v)
        return (
            gap - float(np.dot(ww, miss)),
            float(np.dot(ww * ww, miss * expit(-v))),
        )

    def f(lam: float) -> float:
        v = log_1m - lam * ww - log_pi
        return lam * gap + float(np.sum(log_pi + np.logaddexp(0.0, v)))

    return _chernoff_min(derivs, f)


def log_p_dual(lp_lr: float, lp_match: float) -> float:
    """Return log min(1, 2 min(p_LR, p_match)) (D:L110).

    Args:
        lp_lr: log p of the clipped LR test.
        lp_match: log p of the race-match test.

    Returns:
        log p_dual.

    Raises:
        ValueError: If an input is NaN or positive.
    """
    lo = min(_log_p(lp_lr, "lp_lr"), _log_p(lp_match, "lp_match"))
    return min(0.0, _LOG2 + lo)


def log_bonferroni(log_p: float, factor: float) -> float:
    """Return log min(1, factor * p) for a multiplicity factor >= 1.

    Args:
        log_p: log p of the best of `factor` tests.
        factor: Number (or weighted count) of tests, e.g. N 2^k_P;
            Python ints of any size are exact.

    Returns:
        Corrected log p.

    Raises:
        ValueError: If log_p is NaN or positive, or factor < 1 or not
            finite.
    """
    lp = _log_p(log_p, "log_p")
    if not factor >= 1 or (not isinstance(factor, int) and math.isinf(factor)):
        raise ValueError(f"factor must be finite and >= 1, got {factor}")
    return min(0.0, math.log(factor) + lp)


def log_union_bound(log_p: np.ndarray, counts: np.ndarray) -> float:
    """Return log min(1, sum_i counts_i p_i), e.g. sum_S n_S p_{S^c}.

    Args:
        log_p: log p per term.
        counts: Nonnegative multiplicity per term; zero terms are
            skipped.

    Returns:
        Corrected log p; -inf when every count is 0.

    Raises:
        ValueError: If shapes differ, a log p is NaN or positive, or a
            count is negative or not finite.
    """
    lp = _vector(log_p, "log_p")
    n = _vector(counts, "counts")
    if lp.shape != n.shape:
        raise ValueError(f"shape mismatch {lp.shape} vs {n.shape}")
    if (lp > 0.0).any():
        raise ValueError("log_p must be <= 0")
    if (n < 0.0).any() or not np.isfinite(n).all():
        raise ValueError("counts must be finite and >= 0")
    keep = n > 0.0
    if not keep.any():
        return -math.inf
    return min(0.0, float(logsumexp(np.log(n[keep]) + lp[keep])))


def scan_windows(
    n: int,
    L0: int = 32,
    ratio: float = 1.5,
    stride_frac: int = 4,
) -> list[tuple[int, int]]:
    """Return the multiscale scan windows over n scored positions (§9.1).

    Lengths L_i = floor(L0 ratio^i) while L_i < n, in exact rational
    arithmetic with ratio read as its shortest decimal (as
    `params.share_fractions` reads shares); starts 0, s_i, 2 s_i, ...
    <= n - L_i with s_i = max(1, floor(L_i / stride_frac)), plus the
    tail start n - L_i when missing. Repeated lengths are scanned once.

    Args:
        n: Number of scored positions.
        L0: Shortest window length.
        ratio: Length growth factor, > 1.
        stride_frac: Stride divisor (4 = quarter-window stride).

    Returns:
        Half-open (start, end) windows, by length then start; empty
        when n <= L0.

    Raises:
        ValueError: If n < 0, L0 < 1, ratio <= 1 or stride_frac < 1.
    """
    n = _count(n, "n")
    L0 = _count(L0, "L0")
    stride_frac = _count(stride_frac, "stride_frac")
    if L0 < 1 or stride_frac < 1 or not ratio > 1.0:
        raise ValueError(
            f"need L0 >= 1, stride_frac >= 1, ratio > 1; got {L0}, "
            f"{stride_frac}, {ratio}"
        )
    growth = Fraction(str(ratio))
    exact = Fraction(L0)
    windows: list[tuple[int, int]] = []
    prev = 0
    while (length := math.floor(exact)) < n:
        if length > prev:
            stride = max(1, length // stride_frac)
            starts = list(range(0, n - length + 1, stride))
            if starts[-1] != n - length:
                starts.append(n - length)
            windows.extend((st, st + length) for st in starts)
            prev = length
        exact *= growth
    return windows


def log_p_scan(lp_whole: float, lp_windows: Sequence[float]) -> float:
    """Return log min(1, 2 p_whole, 2W min_w p_w) (D:L132).

    Args:
        lp_whole: log p of the whole text.
        lp_windows: log p of each of the W scanned windows.

    Returns:
        Scan-corrected log p; `lp_whole` itself when W = 0.

    Raises:
        ValueError: If an input is NaN or positive.
    """
    whole = _log_p(lp_whole, "lp_whole")
    lw = _vector(np.asarray(lp_windows, dtype=np.float64).ravel(), "lp_w")
    if (lw > 0.0).any():
        raise ValueError("lp_windows must be <= 0")
    if lw.size == 0:
        return whole
    return min(0.0, _LOG2 + whole, math.log(2 * lw.size) + float(lw.min()))
