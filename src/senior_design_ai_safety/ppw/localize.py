"""PPW span localization: two-state HMM over an artifact's tokens (§9.2).

Runs only after a private AUTHENTICATED decision, with the authenticated
hypothesis h* = (a*, nu*); it restricts that relationship and is not a test
(D:L136). The chain runs over every token position t = 0..T-1 [novel; the
experiments notes' alternative chains over private slots only]. States
1 = owner, 0 = other; stay 0.98, switch 0.02, prior 0.5 [novel]. Emission
log-ratio `ell_t = log e_t(1) / e_t(0)`:

- private slot: `ell_t = max(-log p_hat_t - a_t E_t(h*), -B)` with
  `a_t = 1/p_hat_t - 1`, `E_t(h*) = -log u_t(x_t; eta_t(h*))` and B = 8.
  This is the spec's adversarial correction E1: the draft-literal
  `-log p_hat_t - min(a_t E_t, B)` is positive for every foreign token with
  `p_hat_t < e^-8`. Under H0 the mean is `c - a + a e^{-(c+B)/a}` < 0
  (`c = -log p_hat`); under H1 it is `c - (1-p) + (1-p) e^{-(c+B)/(1-p)}`
  > 0. No `+B` cap: ell <= -log 1e-12. [novel]
- text-only fallback (no scoring LM): the same formula at p_hat = 1/2,
  `max(log 2 - E_t, -B)` [novel: the floor follows E1].
- every other position (A/O slots, skipped or repeated contexts, the first
  h tokens): 0.

Tokens with posterior >= 0.9 are retained; each maximal retained run loses
6 tokens at each internal boundary (not at the text's start or end), and
empty runs are dropped. Also: splice-table authority metrics (E10).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.special import expit

from senior_design_ai_safety.ppw.codeword import chunks, codeword
from senior_design_ai_safety.ppw.keys import KeyRing
from senior_design_ai_safety.ppw.params import ADDRESS_BITS, PPWParams
from senior_design_ai_safety.ppw.prf import TOKEN_BITS, as_uint64, slot_uniforms
from senior_design_ai_safety.ppw.slots import SlotPlan, eta_chunk
from senior_design_ai_safety.ppw.stats import LR_CLIP, lr_coefficients

HMM_PRIOR = 0.5
TEXT_ONLY_P_HAT = 0.5


def _bool_mask(values: object, name: str) -> np.ndarray:
    arr = np.asarray(values)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be 1-D, got shape {arr.shape}")
    if arr.dtype != np.bool_:
        raise TypeError(f"{name} must be a bool array, got {arr.dtype}")
    return arr


def _probability(value: float, name: str) -> float:
    x = float(value)
    if not 0.0 < x < 1.0:
        raise ValueError(f"{name}={value} must be in (0, 1)")
    return x


def slot_llr(
    e: np.ndarray, p_hat: np.ndarray | None = None, B: float = LR_CLIP
) -> np.ndarray:
    """Return private-slot emission log-ratios `max(-log p_hat - a E, -B)`.

    Args:
        e: E_t = -log u_t(x_t; eta_t(h*)) per private slot.
        p_hat: Scoring-LM probabilities of the observed tokens (same shape
            as `e`), clipped to [1e-12, 1]; None = text-only fallback
            (p_hat = 1/2).
        B: Floor magnitude.

    Returns:
        float64 log-ratios in [-B, -log 1e-12], shape of `e`.

    Raises:
        ValueError: If e is negative or non-finite, p_hat is invalid or
            misshaped, or B <= 0.
    """
    e_arr = np.asarray(e, dtype=np.float64)
    if not np.all(np.isfinite(e_arr)) or (e_arr < 0.0).any():
        raise ValueError("e must be finite and >= 0")
    if not math.isfinite(B) or B <= 0.0:
        raise ValueError(f"B={B} must be finite and > 0")
    if p_hat is None:
        p_arr = np.full(e_arr.shape, TEXT_ONLY_P_HAT)
    else:
        p_arr = np.asarray(p_hat, dtype=np.float64)
        if p_arr.shape != e_arr.shape:
            raise ValueError(
                f"p_hat shape {p_arr.shape} != e shape {e_arr.shape}"
            )
    a = lr_coefficients(p_arr)
    return np.maximum(np.log1p(a) - a * e_arr, -B)


def private_exponents(
    tokens: Sequence[int],
    plan: SlotPlan,
    keys: KeyRing,
    p: PPWParams,
    address: int,
    nonce: int,
) -> np.ndarray:
    """Return E_t(h*) at the private slots of `plan`, in plan order.

    `E_t = -log u_t(x_t; (j_t << 32) | c_{j_t}(address, nonce))` with the
    private race key and `p.prf`, exactly as the sampler embeds (§4.4).

    Args:
        tokens: The artifact's token ids.
        plan: `slots.plan_slots(tokens, keys, p, ...)`.
        keys: The owner's key ring.
        p: Parameters.
        address: Authenticated record address a*.
        nonce: Authenticated private nonce nu*.

    Returns:
        float64 array, one entry per slot with layer 'P'.

    Raises:
        ValueError: If `plan` does not match `tokens` or h*, or ids are out
            of range.
    """
    toks = _check_plan(tokens, plan, p)
    if not isinstance(address, int | np.integer) or not (
        0 <= int(address) < 2**ADDRESS_BITS
    ):
        raise ValueError(f"address={address!r} outside [0, 2^32)")
    if not isinstance(nonce, int | np.integer) or not (
        0 <= int(nonce) < 2**p.k_P
    ):
        raise ValueError(f"nonce={nonce!r} outside [0, 2^{p.k_P})")
    code = chunks(codeword(keys, int(address), int(nonce)), p.K, p.width)
    private = np.flatnonzero(plan.layer == "P")
    out = np.empty(private.size, dtype=np.float64)
    for i, s in enumerate(private):
        j = int(plan.chunk[s])
        eta = eta_chunk(j, int(code[j]))
        ctx = [int(c) for c in plan.ctx[s]]
        x = int(toks[plan.pos[s]])
        u = slot_uniforms(keys.K_P_race, "P", ctx, eta, x, p.prf)
        out[i] = -math.log(float(u))
    return out


def _check_plan(
    tokens: Sequence[int], plan: SlotPlan, p: PPWParams
) -> np.ndarray:
    toks = as_uint64(tokens, "tokens", TOKEN_BITS)
    if toks.ndim != 1:
        raise ValueError("tokens must be 1-D")
    n = plan.pos.size
    if plan.ctx.shape != (n, p.h) or plan.chunk.shape != (n,):
        raise ValueError("plan arrays disagree with each other or with p.h")
    if plan.layer.shape != (n,):
        raise ValueError("plan.layer must have one entry per slot")
    if n == 0:
        return toks
    if plan.pos.min() < p.h or plan.pos.max() >= toks.size:
        raise ValueError("plan positions outside [h, len(tokens))")
    idx = plan.pos[:, None] - p.h + np.arange(p.h)
    if not np.array_equal(toks[idx].astype(np.int64), plan.ctx):
        raise ValueError("plan contexts do not match tokens")
    private = plan.layer == "P"
    k = plan.chunk[private]
    if k.size and (k.min() < 0 or k.max() >= p.K):
        raise ValueError("private slot chunk index outside [0, K)")
    return toks


def private_llr(
    tokens: Sequence[int],
    plan: SlotPlan,
    keys: KeyRing,
    p: PPWParams,
    address: int,
    nonce: int,
    p_hat: np.ndarray | None = None,
) -> np.ndarray:
    """Return the per-token emission log-ratios ell_t of an artifact.

    Args:
        tokens: The artifact's T token ids.
        plan: `slots.plan_slots(tokens, keys, p, ...)`.
        keys: The owner's key ring.
        p: Parameters (`B`, `prf`, codeword shape).
        address: Authenticated record address a*.
        nonce: Authenticated private nonce nu*.
        p_hat: (T,) scoring-LM probability of each observed token; only
            private-slot entries are read. None = text-only fallback.

    Returns:
        (T,) float64 log-ratios; 0 outside private slots.

    Raises:
        ValueError: If `plan` does not match `tokens`, or p_hat is
            misshaped or invalid at a private slot.
    """
    e = private_exponents(tokens, plan, keys, p, address, nonce)
    n_tokens = len(tokens)
    pos = plan.pos[plan.layer == "P"]
    p_sel = None
    if p_hat is not None:
        p_arr = np.asarray(p_hat, dtype=np.float64)
        if p_arr.shape != (n_tokens,):
            raise ValueError(f"p_hat must have shape ({n_tokens},)")
        p_sel = p_arr[pos]
    ell = np.zeros(n_tokens, dtype=np.float64)
    ell[pos] = slot_llr(e, p_sel, p.B)
    return ell


def hmm_posterior(
    ell: np.ndarray, switch: float = 0.02, prior: float = HMM_PRIOR
) -> np.ndarray:
    """Return P(s_t = owner | x) by log-space forward-backward.

    Args:
        ell: (T,) emission log-ratios log e_t(owner) / e_t(other).
        switch: Per-token state switch probability.
        prior: P(s_0 = owner).

    Returns:
        (T,) float64 posteriors.

    Raises:
        ValueError: If ell is not 1-D finite, or switch / prior is not in
            (0, 1).
    """
    x = np.asarray(ell, dtype=np.float64)
    if x.ndim != 1 or not np.all(np.isfinite(x)):
        raise ValueError("ell must be a 1-D finite array")
    switch = _probability(switch, "switch")
    prior = _probability(prior, "prior")
    n = x.size
    if n == 0:
        return np.empty(0, dtype=np.float64)
    ls, lw = math.log1p(-switch), math.log(switch)
    lx = x.tolist()
    fwd = np.empty((n, 2))
    a0, a1 = math.log1p(-prior), math.log(prior) + lx[0]
    fwd[0] = a0, a1
    for t in range(1, n):
        n0 = np.logaddexp(a0 + ls, a1 + lw)
        n1 = np.logaddexp(a0 + lw, a1 + ls) + lx[t]
        top = max(n0, n1)
        a0, a1 = n0 - top, n1 - top
        fwd[t] = a0, a1
    bwd = np.zeros((n, 2))
    b0 = b1 = 0.0
    for t in range(n - 2, -1, -1):
        c1 = b1 + lx[t + 1]
        n0 = np.logaddexp(ls + b0, lw + c1)
        n1 = np.logaddexp(lw + b0, ls + c1)
        top = max(n0, n1)
        b0, b1 = n0 - top, n1 - top
        bwd[t] = b0, b1
    return expit((fwd[:, 1] + bwd[:, 1]) - (fwd[:, 0] + bwd[:, 0]))


def retained_runs(mask: np.ndarray) -> tuple[tuple[int, int], ...]:
    """Return the maximal True runs of a 1-D bool mask as (start, stop).

    Args:
        mask: (T,) bool.

    Returns:
        Half-open runs in increasing order.
    """
    m = _bool_mask(mask, "mask").astype(np.int8)
    edges = np.diff(np.concatenate(([0], m, [0])))
    starts = np.flatnonzero(edges == 1)
    stops = np.flatnonzero(edges == -1)
    return tuple((int(s), int(e)) for s, e in zip(starts, stops, strict=True))


def retained_mask(
    post: np.ndarray, thr: float = 0.9, trim: int = 6
) -> np.ndarray:
    """Return the trusted-token mask: posterior >= thr, internally trimmed.

    Each maximal run [s, e] (inclusive) becomes [s + trim, e - trim], where
    the start is kept at 0 and the end at T-1; empty runs are dropped.

    Args:
        post: (T,) posteriors in [0, 1].
        thr: Retention threshold in (0, 1].
        trim: Tokens removed at each internal boundary.

    Returns:
        (T,) bool mask.

    Raises:
        ValueError: If post is not 1-D in [0, 1], thr is outside (0, 1],
            or trim is negative.
    """
    q = np.asarray(post, dtype=np.float64)
    if q.ndim != 1 or np.isnan(q).any() or (q < 0).any() or (q > 1).any():
        raise ValueError("post must be a 1-D array in [0, 1]")
    if not 0.0 < float(thr) <= 1.0:
        raise ValueError(f"thr={thr} must be in (0, 1]")
    if not isinstance(trim, int | np.integer) or trim < 0:
        raise ValueError(f"trim={trim!r} must be an int >= 0")
    n = q.size
    out = np.zeros(n, dtype=bool)
    for s, stop in retained_runs(q >= thr):
        e = stop - 1
        if s > 0:
            s += int(trim)
        if e < n - 1:
            e -= int(trim)
        if s <= e:
            out[s : e + 1] = True
    return out


@dataclass(frozen=True, eq=False)
class Localization:
    """HMM localization of one authenticated artifact.

    Attributes:
        posterior: (T,) P(owner) per token.
        retained: (T,) bool trusted mask after the threshold and trim.
    """

    posterior: np.ndarray
    retained: np.ndarray


def localize(ell: np.ndarray, p: PPWParams) -> Localization:
    """Run the HMM with `p.hmm_switch`, prior 0.5, `p.hmm_post`, `p.hmm_trim`.

    Args:
        ell: (T,) emission log-ratios (`private_llr`).
        p: Parameters.

    Returns:
        Posterior and retained mask (read-only arrays).
    """
    post = hmm_posterior(ell, p.hmm_switch, HMM_PRIOR)
    keep = retained_mask(post, p.hmm_post, p.hmm_trim)
    post.setflags(write=False)
    keep.setflags(write=False)
    return Localization(posterior=post, retained=keep)


@dataclass(frozen=True)
class SpliceAuthority:
    """Trusted-token counts of one splice trial.

    Attributes:
        n_owner: Owner tokens.
        n_foreign: Foreign tokens (every token not from the owner).
        owner_trusted: Owner tokens trusted.
        foreign_trusted: Foreign tokens trusted.
    """

    n_owner: int
    n_foreign: int
    owner_trusted: int
    foreign_trusted: int

    @property
    def owner_fraction(self) -> float | None:
        """Fraction of owner tokens trusted; None without owner tokens."""
        return self.owner_trusted / self.n_owner if self.n_owner else None

    @property
    def foreign_fraction(self) -> float | None:
        """Fraction of foreign tokens trusted; None without foreign tokens."""
        if not self.n_foreign:
            return None
        return self.foreign_trusted / self.n_foreign


def splice_authority(
    is_owner: np.ndarray, trusted: np.ndarray
) -> SpliceAuthority:
    """Count trusted owner and foreign tokens of one trial (E10).

    Args:
        is_owner: (T,) bool ground truth, True for owner tokens.
        trusted: (T,) bool trusted mask; all False when the trial did not
            authenticate, all True under whole-text authority.

    Returns:
        The trial's counts.
    """
    own = _bool_mask(is_owner, "is_owner")
    tr = _bool_mask(trusted, "trusted")
    if own.shape != tr.shape:
        raise ValueError(f"shape mismatch {own.shape} vs {tr.shape}")
    return SpliceAuthority(
        n_owner=int(own.sum()),
        n_foreign=int((~own).sum()),
        owner_trusted=int((own & tr).sum()),
        foreign_trusted=int((~own & tr).sum()),
    )


@dataclass(frozen=True)
class SpliceSummary:
    """Splice-table authority columns over trials (tab:splice).

    Attributes:
        n_trials: Trials summarized.
        foreign_mean: Mean fraction of foreign tokens trusted, over trials
            with foreign tokens; None if there are none.
        foreign_any: Fraction of those trials with any foreign token
            trusted; None if there are none.
        owner_retained: Mean fraction of owner tokens trusted, over trials
            with owner tokens; None if there are none (the table's "--").
    """

    n_trials: int
    foreign_mean: float | None
    foreign_any: float | None
    owner_retained: float | None


def summarize_splice(trials: Sequence[SpliceAuthority]) -> SpliceSummary:
    """Average per-trial splice counts into the table's columns.

    Args:
        trials: One `SpliceAuthority` per trial (unauthenticated trials
            included, with nothing trusted).

    Returns:
        The summary.

    Raises:
        ValueError: If `trials` is empty.
    """
    if not trials:
        raise ValueError("no trials")
    foreign = [t for t in trials if t.n_foreign]
    owner = [t.owner_fraction for t in trials if t.n_owner]
    return SpliceSummary(
        n_trials=len(trials),
        foreign_mean=(
            float(np.mean([t.foreign_fraction for t in foreign]))
            if foreign
            else None
        ),
        foreign_any=(
            float(np.mean([t.foreign_trusted > 0 for t in foreign]))
            if foreign
            else None
        ),
        owner_retained=float(np.mean(owner)) if owner else None,
    )
