"""Exponential-tilt baseline sampler (spec §11.3, D:L324).

At each tournament-eligible position, `p'(x) ∝ p(x) exp(lam s(x))` with
`s(x) = sum_l (2 g_l(x) - 1)` over the same L keyed round bits as the
tournament (`tournament.round_bits`), then x ~ p' with an RNG independent
of every key. [novel: s and lam, plan decision R4] Detection reuses the
tournament's per-layer binomial counts and private decoders
(`tournament.tournament_evidence`, `layer_log_p`, `decode_db`,
`decode_blind`). In this sum form, `lam` equals `lam_mean / (2 L)` of the
mean-bit form in the experiments notes (E20).
"""

from __future__ import annotations

import math

import numpy as np

from senior_design_ai_safety.ppw.sampler import check_probs
from senior_design_ai_safety.ppw.tournament import (
    TournamentState,
    check_bits,
    reweighted_step,
)


def _check_lam(lam: float) -> float:
    value = float(lam)
    if not math.isfinite(value) or value < 0.0:
        raise ValueError(f"lam must be finite and >= 0, got {lam}")
    return value


def tilt_scores(g: object) -> np.ndarray:
    """Return `s(x) = sum_l (2 g_l(x) - 1)` from (L, V) round bits.

    Args:
        g: (L, V) bits.

    Returns:
        (V,) int64 scores in [-L, L].
    """
    b = np.asarray(g)
    if b.ndim != 2:
        raise ValueError(f"g must be 2-D (L, V), got shape {b.shape}")
    bits = check_bits(b, b.shape[1]).astype(np.int64)
    return 2 * bits.sum(axis=0) - bits.shape[0]


def tilt(p: object, s: object, lam: float) -> np.ndarray:
    """Return `p'(x) = p(x) exp(lam s(x)) / Z` (float64).

    Zero-probability tokens stay at zero; `lam = 0` returns p.

    Args:
        p: (V,) probabilities summing to 1 within 1e-4 (renormalized).
        s: (V,) finite scores.
        lam: Tilt strength, finite and >= 0.

    Returns:
        (V,) tilted probabilities summing to 1.
    """
    probs = check_probs(p)
    sa = np.asarray(s, dtype=np.float64)
    if sa.shape != probs.shape:
        raise ValueError(f"s shape {sa.shape} != p shape {probs.shape}")
    if not np.all(np.isfinite(sa)):
        raise ValueError("s must be finite")
    if _check_lam(lam) == 0.0:
        return probs
    support = probs > 0
    logits = np.full(probs.shape, -np.inf)
    logits[support] = np.log(probs[support]) + lam * sa[support]
    out = np.exp(logits - logits[support].max())
    return out / out.sum()


def sample_step(
    p: object,
    state: TournamentState,
    lam: float,
    ids: object | None = None,
) -> int:
    """Sample one token with the exponential tilt; mutates `state`.

    Args:
        p: (V,) next-token probabilities summing to 1 within 1e-4.
        state: Message state (tournament keys, rounds and address).
        lam: Tilt strength, finite and >= 0.
        ids: (V,) token ids of the entries of p; None = 0..V-1.

    Returns:
        The chosen token id.
    """
    lam = _check_lam(lam)
    return reweighted_step(
        p, state, lambda q, g: tilt(q, tilt_scores(g), lam), ids
    )
