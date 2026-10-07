"""Shared-round tournament sampler and its binomial detectors (spec §11).

At each eligible position (the PPW skip rules: t >= h, first occurrence
of the context, no special id) the sampler applies L = n_A + n_O + n_P
keyed rounds in the order A..A, O..O, P..P,
`p_l(x) = p_{l-1}(x) (1 + g_l(x) - E_{p_{l-1}} g_l)` (D:L288; transformers
SynthID `update_scores`), then samples x ~ p_L with an RNG independent of
every key. `g_l(x)` is the lsb of the PRF word of the layer key, context,
`eta_l` and x. A and O rounds use `eta_l = l`; private round l carries
byte j = (l - n_A - n_O) mod 4 of the fixed 32-bit address (no nonce,
D:L283) with `eta_l = (l << 40) | (j << 32) | byte`. [novel: round order,
byte mapping and eta encoding, spec §15 #44]

Under H0 each layer's match count is Binomial(n R, 1/2) (D:L290); with
integer round weights the null is the exact convolution of scaled
binomials (D:L322). Private decoding scores `S(a) = sum_j T_j[a_j]` over
the four address bytes: DB-constrained (argmax over the owner's records,
foreign-text bound `N p` and the record-confusion bound
`sum_S n_S p_{S^c}` over shared-byte subsets) or blind (per-byte argmax,
bound `2^32 p`, then DB lookup; a miss is INVALID). Both private decoders
use the PPW levels (alpha_FA, alpha_conf, alpha_likely). [novel, A21]
"""

from __future__ import annotations

import math
import operator
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import brentq
from scipy.special import expit, gammaln

from senior_design_ai_safety.ppw.codeword import chunks
from senior_design_ai_safety.ppw.decode_private import Status
from senior_design_ai_safety.ppw.keys import KeyRing, OrgMode
from senior_design_ai_safety.ppw.params import ADDRESS_BITS, PPWParams
from senior_design_ai_safety.ppw.prf import TOKEN_BITS, as_uint64, slot_words
from senior_design_ai_safety.ppw.sampler import PROB_SUM_TOL, plain_index
from senior_design_ai_safety.ppw.slots import plan_slots
from senior_design_ai_safety.ppw.stats import log_bonferroni, log_union_bound

ADDRESS_BYTES = 4
BYTE_VALUES = 256
MAX_ROUNDS = 2**24
MAX_WEIGHT = 8
BLIND_HYPOTHESES = 2**ADDRESS_BITS
_ROUND_SHIFT = 40
_BYTE_SHIFT = 32
_LOG2 = math.log(2.0)
_ALL_BYTES = (0, 1, 2, 3)


def _count(value: int, name: str) -> int:
    if isinstance(value, bool):
        raise TypeError(f"{name} must be an integer, got {value!r}")
    try:
        n = operator.index(value)
    except TypeError as err:
        raise TypeError(f"{name} must be an integer, got {value!r}") from err
    if n < 0:
        raise ValueError(f"{name} must be >= 0, got {n}")
    return n


@dataclass(frozen=True)
class TournamentConfig:
    """Round allocation and optional detector weights of the tournament.

    Draft allocations: (2, 3, 20) default, (0, 0, 32) private-only,
    (8, 0, 0) AI-only, (4, 3, 20), (4, 4, 12) (D:L300-310).

    Attributes:
        n_A: General (AI) rounds.
        n_O: Organization rounds.
        n_P: Private rounds; a multiple of 4 (one address byte each).
        weights: Per-round integer detector weights >= 1, length L; None
            means unweighted. The sampler ignores them.
    """

    n_A: int = 2
    n_O: int = 3
    n_P: int = 20
    weights: tuple[int, ...] | None = None

    def __post_init__(self) -> None:
        for name in ("n_A", "n_O", "n_P"):
            _count(getattr(self, name), name)
        if not 1 <= self.n_rounds < MAX_ROUNDS:
            raise ValueError(f"need 1 <= L < 2^24 rounds, got {self.n_rounds}")
        if self.n_P % ADDRESS_BYTES:
            raise ValueError(f"n_P={self.n_P} must be a multiple of 4")
        if self.weights is not None:
            w = tuple(_count(x, "weight") for x in self.weights)
            if len(w) != self.n_rounds or min(w) < 1:
                raise ValueError(
                    f"weights must be {self.n_rounds} integers >= 1, got {w}"
                )
            object.__setattr__(self, "weights", w)

    @property
    def n_rounds(self) -> int:
        """The number of rounds L."""
        return self.n_A + self.n_O + self.n_P

    def rounds(self, layer: str) -> range:
        """Return the round indices of `layer` ('A', 'O' or 'P')."""
        if layer == "A":
            return range(0, self.n_A)
        if layer == "O":
            return range(self.n_A, self.n_A + self.n_O)
        if layer == "P":
            return range(self.n_A + self.n_O, self.n_rounds)
        raise ValueError(f"unknown layer {layer!r}")

    def round_weights(self) -> np.ndarray:
        """The (L,) int64 detector weights (ones when unweighted)."""
        if self.weights is None:
            return np.ones(self.n_rounds, dtype=np.int64)
        return np.array(self.weights, dtype=np.int64)


def private_byte_index(cfg: TournamentConfig) -> np.ndarray:
    """Return the address byte j carried by each private round, (n_P,)."""
    return np.arange(cfg.n_P, dtype=np.int64) % ADDRESS_BYTES


def private_etas(cfg: TournamentConfig) -> np.ndarray:
    """Return `eta = (l << 40) | (j << 32) | v` for private rounds x bytes.

    Args:
        cfg: Round allocation.

    Returns:
        (n_P, 256) uint64; row i is global round `n_A + n_O + i`.
    """
    r = cfg.rounds("P")
    rounds = np.arange(r.start, r.stop, dtype=np.uint64)
    j = private_byte_index(cfg).astype(np.uint64)
    v = np.arange(BYTE_VALUES, dtype=np.uint64)
    hi = (rounds << np.uint64(_ROUND_SHIFT)) | (j << np.uint64(_BYTE_SHIFT))
    return hi[:, None] | v[None, :]


def address_bytes(address: object) -> np.ndarray:
    """Return the little-end bytes `(a >> 8j) & 255` of 32-bit addresses.

    Args:
        address: Addresses (scalar or array) in [0, 2^32).

    Returns:
        int64 array of shape `address.shape + (4,)`.
    """
    return chunks(address, ADDRESS_BYTES, 8)


def _org_key(keys: KeyRing) -> bytes:
    if keys.K_O is None:
        raise ValueError("tournament org rounds need an org key (K_O)")
    if keys.org_mode is OrgMode.TOKEN:
        raise ValueError("tournament org rounds are undefined in token mode")
    return keys.K_O


def round_bits(
    keys: KeyRing,
    p: PPWParams,
    cfg: TournamentConfig,
    ctx: Sequence[int],
    ids: object,
    address: int,
) -> np.ndarray:
    """Return the keyed round bits `g_l(x)` of every round for token ids.

    Args:
        keys: Sender (or verifier) key ring.
        p: Parameters (`prf`).
        cfg: Round allocation.
        ctx: Context token ids of the position.
        ids: (V,) token ids.
        address: 32-bit record address carried by the private rounds.

    Returns:
        (L, V) uint8 bits in round order.
    """
    x = as_uint64(ids, "ids", TOKEN_BITS)
    if x.ndim != 1:
        raise ValueError("ids must be 1-D")
    ctx = tuple(int(c) for c in ctx)
    parts = []
    a_r, o_r = cfg.rounds("A"), cfg.rounds("O")
    if a_r:
        eta = np.arange(a_r.start, a_r.stop)
        parts.append(slot_words(keys.K_A, "A", ctx, eta, x, p.prf))
    if o_r:
        eta = np.arange(o_r.start, o_r.stop)
        parts.append(slot_words(_org_key(keys), "O", ctx, eta, x, p.prf))
    if cfg.n_P:
        byte = address_bytes(address)[private_byte_index(cfg)]
        eta = private_etas(cfg)[np.arange(cfg.n_P), byte]
        parts.append(slot_words(keys.K_P_race, "P", ctx, eta, x, p.prf))
    return (np.concatenate(parts) & np.uint64(1)).astype(np.uint8)


def check_probs(p: object) -> np.ndarray:
    """Return p as float64 renormalized to 1, raising unless it is a pmf.

    Args:
        p: (V,) finite, nonnegative values summing to 1 within 1e-4.

    Returns:
        (V,) float64 probabilities.
    """
    a = np.asarray(p, dtype=np.float64)
    if a.ndim != 1 or a.size == 0:
        raise ValueError("p must be a non-empty 1-D array")
    if not np.all(np.isfinite(a)) or np.any(a < 0):
        raise ValueError("p must be finite and >= 0")
    total = float(a.sum())
    if abs(total - 1.0) > PROB_SUM_TOL:
        raise ValueError(f"p sums to {total}, not 1")
    return a / total


def check_bits(g: object, size: int) -> np.ndarray:
    """Return (L, size) round bits as bool, raising on any non-bit value.

    Args:
        g: (L, size) bool or 0/1 integers.
        size: Expected number of columns V.

    Returns:
        (L, size) bool array.
    """
    b = np.asarray(g)
    if b.ndim != 2 or b.shape[1] != size:
        raise ValueError(f"g must have shape (L, {size}), got {b.shape}")
    if b.dtype != np.bool_:
        if b.dtype.kind not in "iu" or not np.isin(b, (0, 1)).all():
            raise ValueError("g must contain only bits 0/1")
        b = b.astype(bool)
    return b


def tournament_update(p: object, g: object) -> np.ndarray:
    """Apply the tournament rounds `p_l = p_{l-1} (1 + g_l - E g_l)`.

    Each round multiplies by `1 + m0` where `g = 1` and by `m0` where
    `g = 0`, with `m0 = 1 - E g` the normalized mass of `g = 0` tokens;
    this equals the D:L288 update, keeps every factor >= 0 and preserves
    the total mass.

    Args:
        p: (V,) probabilities summing to 1 within 1e-4 (renormalized).
        g: (L, V) bits, rounds in application order.

    Returns:
        (V,) float64 p_L.
    """
    q = check_probs(p)
    for row in check_bits(g, q.size):
        m0 = float(q[~row].sum()) / float(q.sum())
        q = q * np.where(row, 1.0 + m0, m0)
    return q


@dataclass(eq=False)
class TournamentState:
    """Per-message tournament (or tilt) sampler state.

    Attributes:
        keys: Sender key ring.
        params: Parameters (`h`, `prf`).
        cfg: Round allocation.
        address: Sender record address (fixed representation).
        rng_plain: Sampling RNG, independent of every key.
        seen: Evidence-scope contexts.
        special_ids: Ids whose presence in a context forces plain
            sampling.
        tokens: Generated tokens so far.
        embedded: Per token, whether the rounds were applied.
    """

    keys: KeyRing
    params: PPWParams
    cfg: TournamentConfig
    address: int
    rng_plain: np.random.Generator
    seen: set[tuple[int, ...]] = field(default_factory=set)
    special_ids: frozenset[int] = frozenset()
    tokens: list[int] = field(default_factory=list)
    embedded: list[bool] = field(default_factory=list)

    def __post_init__(self) -> None:
        a = self.address
        if not isinstance(a, int | np.integer) or not 0 <= a < 2**32:
            raise ValueError(f"address={a!r} must be an int in [0, 2^32)")
        self.address = int(a)
        if not isinstance(self.rng_plain, np.random.Generator):
            raise TypeError("rng_plain must be a numpy Generator")
        if self.cfg.n_O:
            _org_key(self.keys)
        self.special_ids = frozenset(int(i) for i in self.special_ids)


def begin_step(state: TournamentState) -> tuple[int, ...] | None:
    """Return the context of a fresh eligible position, else None.

    Marks the context seen at its first textual occurrence (as
    `slots.plan_slots`).

    Args:
        state: Message state; `state.seen` is updated.

    Returns:
        The context, or None for a plain position.
    """
    h = state.params.h
    t = len(state.tokens)
    if t < h:
        return None
    ctx = tuple(state.tokens[t - h :])
    if ctx in state.seen:
        return None
    state.seen.add(ctx)
    if not state.special_ids.isdisjoint(ctx):
        return None
    return ctx


def reweighted_step(
    p: object,
    state: TournamentState,
    reweight: Callable[[np.ndarray, np.ndarray], np.ndarray],
    ids: object | None = None,
) -> int:
    """Sample one token after reweighting p with the keyed round bits.

    Args:
        p: (V,) next-token probabilities summing to 1 within 1e-4.
        state: Message state; mutated.
        reweight: Maps (support probabilities, (L, |support|) bits) to
            support probabilities summing to 1.
        ids: (V,) token ids of the entries of p; None = 0..V-1.

    Returns:
        The chosen token id.
    """
    probs = check_probs(p)
    if ids is None:
        id_arr = np.arange(probs.size, dtype=np.uint64)
    else:
        id_arr = as_uint64(ids, "ids", TOKEN_BITS)
        if id_arr.shape != probs.shape:
            raise ValueError("ids must have the shape of p")
    ctx = begin_step(state)
    if ctx is None:
        j = plain_index(probs, state.rng_plain)
    else:
        support = np.flatnonzero(probs > 0)
        g = round_bits(
            state.keys,
            state.params,
            state.cfg,
            ctx,
            id_arr[support],
            state.address,
        )
        q = reweight(probs[support], g)
        j = int(support[plain_index(q, state.rng_plain)])
    token = int(id_arr[j])
    state.tokens.append(token)
    state.embedded.append(ctx is not None)
    return token


def sample_step(
    p: object, state: TournamentState, ids: object | None = None
) -> int:
    """Sample one token with the shared-round tournament (§11.1).

    Args:
        p: (V,) next-token probabilities summing to 1 within 1e-4.
        state: Message state; mutated.
        ids: (V,) token ids of the entries of p; None = 0..V-1.

    Returns:
        The chosen token id.
    """
    return reweighted_step(p, state, tournament_update, ids)


@dataclass(frozen=True, eq=False)
class TournamentEvidence:
    """Round bits of the observed tokens at every scored position.

    Attributes:
        cfg: Round allocation (and detector weights).
        pos: (n,) int64 scored positions.
        bits_A: (n, n_A) uint8 A-round bits of x_t.
        bits_O: (n, n_O) uint8 O-round bits of x_t.
        bits_P: (n, n_P, 256) uint8 private-round bits of x_t for every
            value of the round's address byte.
    """

    cfg: TournamentConfig
    pos: np.ndarray
    bits_A: np.ndarray
    bits_O: np.ndarray
    bits_P: np.ndarray

    @property
    def n(self) -> int:
        """The number of scored positions."""
        return int(self.pos.size)


def tournament_evidence(
    tokens: Sequence[int],
    keys: KeyRing,
    p: PPWParams,
    cfg: TournamentConfig,
    seen: set[tuple[int, ...]] | None = None,
    special_ids: frozenset[int] = frozenset(),
) -> TournamentEvidence:
    """Compute the round bits of a message for detection (D:L290).

    Args:
        tokens: Generated token ids of one message (no prompt).
        keys: Verifier key ring (`K_O` needed iff n_O > 0).
        p: Parameters (`h`, `prf`).
        cfg: Round allocation.
        seen: Evidence-scope contexts; updated in place.
        special_ids: Ids never scored.

    Returns:
        The evidence.
    """
    plan = plan_slots(tokens, keys, p, seen, special_ids)
    toks = as_uint64(tokens, "tokens", TOKEN_BITS)
    n = plan.pos.size
    bits_a = np.zeros((n, cfg.n_A), dtype=np.uint8)
    bits_o = np.zeros((n, cfg.n_O), dtype=np.uint8)
    bits_p = np.zeros((n, cfg.n_P, BYTE_VALUES), dtype=np.uint8)
    a_r, o_r = cfg.rounds("A"), cfg.rounds("O")
    eta_a = np.arange(a_r.start, a_r.stop)
    eta_o = np.arange(o_r.start, o_r.stop)
    eta_p = private_etas(cfg)
    k_o = _org_key(keys) if cfg.n_O else None
    one = np.uint64(1)
    for i, (t, c) in enumerate(zip(plan.pos, plan.ctx, strict=True)):
        ctx = tuple(int(v) for v in c)
        x = toks[t]
        if cfg.n_A:
            bits_a[i] = slot_words(keys.K_A, "A", ctx, eta_a, x, p.prf) & one
        if cfg.n_O:
            bits_o[i] = slot_words(k_o, "O", ctx, eta_o, x, p.prf) & one
        if cfg.n_P:
            w = slot_words(keys.K_P_race, "P", ctx, eta_p, x, p.prf)
            bits_p[i] = w & one
    for arr in (bits_a, bits_o, bits_p):
        arr.setflags(write=False)
    return TournamentEvidence(cfg, plan.pos, bits_a, bits_o, bits_p)


def round_matches(ev: TournamentEvidence, address: int) -> np.ndarray:
    """Return the (n, L) round bits of x_t under one address.

    Used to estimate per-depth match rates `q_l` for round weights.

    Args:
        ev: Evidence.
        address: 32-bit address the private rounds are read at.

    Returns:
        (n, L) uint8 bits in round order.
    """
    byte = address_bytes(address)[private_byte_index(ev.cfg)]
    priv = ev.bits_P[:, np.arange(ev.cfg.n_P), byte]
    return np.concatenate([ev.bits_A, ev.bits_O, priv], axis=1)


def quantized_round_weights(q: Sequence[float]) -> tuple[int, ...]:
    """Return round weights `clip(floor(8 r_l + 1/2), 1, 8)` (§11.2).

    `r_l = logit(q_l) / max_l logit(q_l)`; ties round half up. [novel,
    spec §11.2 / A22]

    Args:
        q: Per-round H1 match rates `P(g_l(x_t) = 1)` from calibration
            data disjoint from evaluation, each in (0, 1).

    Returns:
        Integer weights in [1, 8], one per round.

    Raises:
        ValueError: If a rate is outside (0, 1) or no rate exceeds 1/2.
    """
    qa = np.asarray(q, dtype=np.float64)
    if qa.ndim != 1 or qa.size == 0:
        raise ValueError("q must be a non-empty 1-D sequence")
    if not np.all((qa > 0.0) & (qa < 1.0)):
        raise ValueError("match rates must lie in (0, 1)")
    logit = np.log(qa) - np.log1p(-qa)
    top = float(logit.max())
    if not top > 0.0:
        raise ValueError("no round has a match rate above 1/2")
    w = np.floor(MAX_WEIGHT * logit / top + 0.5)
    return tuple(int(v) for v in np.clip(w, 1, MAX_WEIGHT))


def _logsumexp(x: np.ndarray) -> float:
    top = float(x.max())
    if top == -math.inf:
        return top
    return top + math.log(float(np.exp(x - top).sum()))


def _log_comb(n: int, i: np.ndarray) -> np.ndarray:
    return gammaln(n + 1.0) - gammaln(i + 1.0) - gammaln(n - i + 1.0)


def log_binom_tail(k: int, n: int) -> float:
    """Return log P(X >= k) for X ~ Binomial(n, 1/2), exact in log space.

    Note the convention: `scipy.stats.binom.logsf(k)` is log P(X > k).

    Args:
        k: Observed count (any integer).
        n: Number of trials.

    Returns:
        log p; 0.0 for k <= 0 and -inf for k > n.
    """
    k, n = operator.index(k), _count(n, "n")
    if k <= 0:
        return 0.0
    if k > n:
        return -math.inf
    i = np.arange(k, n + 1, dtype=np.float64)
    return min(0.0, _logsumexp(_log_comb(n, i)) - n * _LOG2)


def _weight_groups(weights: Sequence[int], n: int) -> list[tuple[int, int]]:
    n = _count(n, "n")
    w = [_count(x, "weight") for x in weights]
    if w and min(w) < 1:
        raise ValueError("weights must be >= 1")
    return [(wi, n * m) for wi, m in sorted(Counter(w).items()) if n * m]


def _tilted_conv(
    groups: list[tuple[int, int]], theta: float
) -> tuple[float, np.ndarray]:
    """Return (s, c) with `pmf[k] exp(theta k) = c[k] exp(s)`, max c = 1."""
    scale, cur = 0.0, np.ones(1)
    for w, big_n in groups:
        i = np.arange(big_n + 1, dtype=np.float64)
        lt = _log_comb(big_n, i) + theta * w * i
        top = float(lt.max())
        term = np.zeros(w * big_n + 1)
        term[::w] = np.exp(lt - top)
        cur = np.convolve(cur, term)
        peak = float(cur.max())
        cur /= peak
        scale += top - big_n * _LOG2 + math.log(peak)
    return scale, cur


def _saddle(groups: list[tuple[int, int]], g: int) -> float:
    w = np.array([gw for gw, _ in groups], dtype=np.float64)
    big_n = np.array([bn for _, bn in groups], dtype=np.float64)

    def excess(theta: float) -> float:
        return float((w * big_n * expit(w * theta)).sum()) - g

    hi = 1.0
    while excess(hi) < 0.0:
        hi *= 2.0
    return float(brentq(excess, 0.0, hi))


def log_weighted_tail(g: int, weights: Sequence[int], n: int) -> float:
    """Return log P(sum_l w_l B_l >= g) with B_l ~ Binomial(n, 1/2) iid.

    Exact convolution of the scaled binomials (D:L322), evaluated under an
    exponential tilt that centres the pmf at g, so deep tails do not
    underflow. A single distinct weight reduces to `log_binom_tail`.

    Args:
        g: Observed weighted count.
        weights: Integer weight >= 1 of each round.
        n: Scored positions (trials per round).

    Returns:
        log p; 0.0 for g <= 0 and -inf above the maximum score.
    """
    g = operator.index(g)
    groups = _weight_groups(weights, n)
    total = sum(w * big_n for w, big_n in groups)
    if g <= 0:
        return 0.0
    if g > total:
        return -math.inf
    if len(groups) == 1:
        w, big_n = groups[0]
        return log_binom_tail(-(-g // w), big_n)
    if g == total:
        return -sum(big_n for _, big_n in groups) * _LOG2
    theta = 0.0 if 2 * g <= total else _saddle(groups, g)
    scale, cur = _tilted_conv(groups, theta)
    k = np.arange(g, cur.size, dtype=np.float64)
    with np.errstate(divide="ignore"):
        terms = np.log(cur[g:]) + scale - theta * k
    return min(0.0, _logsumexp(terms))


def weighted_null_pmf(weights: Sequence[int], n: int) -> np.ndarray:
    """Return the H0 pmf of `sum_l w_l B_l`, B_l ~ Binomial(n, 1/2).

    Float64 values; entries below ~1e-308 underflow to 0, so use
    `log_weighted_tail` for tail probabilities.

    Args:
        weights: Integer weight >= 1 of each round.
        n: Scored positions (trials per round).

    Returns:
        (sum_l w_l n + 1,) pmf over scores 0..max.
    """
    scale, cur = _tilted_conv(_weight_groups(weights, n), 0.0)
    return cur * math.exp(scale)


def layer_log_p(ev: TournamentEvidence, layer: str) -> float:
    """Return the (weighted) binomial log p of the A or O layer (D:L290).

    No multiplicity is applied: an org verifier searching E epochs takes
    `stats.log_bonferroni(min_e log p_e, E)`.

    Args:
        ev: Evidence.
        layer: 'A' or 'O'.

    Returns:
        log p of the layer's match count.
    """
    if layer not in ("A", "O"):
        raise ValueError(f"layer must be 'A' or 'O', got {layer!r}")
    r = ev.cfg.rounds(layer)
    if not r:
        raise ValueError(f"the configuration has no {layer} rounds")
    bits = ev.bits_A if layer == "A" else ev.bits_O
    w = ev.cfg.round_weights()[r.start : r.stop]
    score = int(bits.sum(axis=0, dtype=np.int64) @ w)
    return log_weighted_tail(score, w, ev.n)


def private_tables(ev: TournamentEvidence) -> np.ndarray:
    """Return per-byte score tables `T_j[v]` (weighted match counts).

    Args:
        ev: Evidence.

    Returns:
        (4, 256) int64; `S(a) = sum_j T_j[a_j]`.
    """
    r = ev.cfg.rounds("P")
    w = ev.cfg.round_weights()[r.start : r.stop]
    counts = ev.bits_P.sum(axis=0, dtype=np.int64) * w[:, None]
    tables = np.zeros((ADDRESS_BYTES, BYTE_VALUES), dtype=np.int64)
    np.add.at(tables, private_byte_index(ev.cfg), counts)
    return tables


def _bytes_log_p(
    ev: TournamentEvidence,
    tables: np.ndarray,
    byte_vals: np.ndarray,
    byte_set: Sequence[int],
) -> float:
    r = ev.cfg.rounds("P")
    w = ev.cfg.round_weights()[r.start : r.stop]
    sel = np.isin(private_byte_index(ev.cfg), byte_set)
    score = int(sum(int(tables[j, byte_vals[j]]) for j in byte_set))
    return log_weighted_tail(score, w[sel], ev.n)


@dataclass(frozen=True)
class PrivateDecision:
    """Result of private tournament decoding.

    Attributes:
        status: AUTHENTICATED, LIKELY, ABSTAIN or INVALID (blind miss).
        address: Decoded address.
        row: Its row in the DB; None for a blind miss.
        log_p: Raw log p of the decoded address.
        log_fa: Foreign-text bound, log min(1, H p), H = N or 2^32.
        log_conf: Record-confusion bound; 0.0 when not computed.
    """

    status: Status
    address: int
    row: int | None
    log_p: float
    log_fa: float
    log_conf: float


def _db(addresses: object) -> tuple[np.ndarray, np.ndarray]:
    addr = as_uint64(addresses, "addresses", ADDRESS_BITS)
    if addr.ndim != 1 or addr.size == 0:
        raise ValueError("addresses must be a non-empty 1-D array")
    if np.unique(addr).size != addr.size:
        raise ValueError("addresses must be unique")
    return addr, address_bytes(addr)


def _private_tables_checked(ev: TournamentEvidence) -> np.ndarray:
    if not ev.cfg.n_P:
        raise ValueError("the configuration has no private rounds")
    return private_tables(ev)


def _confusion_log_p(
    ev: TournamentEvidence,
    tables: np.ndarray,
    by: np.ndarray,
    row: int,
) -> float:
    """Return log min(1, sum_{S proper} n_S p_{S^c}) for record `row`."""
    pattern = (by == by[row]).astype(np.int64) @ (1 << np.arange(4))
    pattern = np.delete(pattern, row)
    counts = np.bincount(pattern, minlength=2**ADDRESS_BYTES)
    log_ps, n_s = [], []
    for subset in range(2**ADDRESS_BYTES - 1):
        if counts[subset]:
            rest = [j for j in _ALL_BYTES if not (subset >> j) & 1]
            log_ps.append(_bytes_log_p(ev, tables, by[row], rest))
            n_s.append(float(counts[subset]))
    return log_union_bound(np.array(log_ps), np.array(n_s))


def _status(log_fa: float, log_conf: float, p: PPWParams) -> Status:
    if log_fa <= math.log(p.alpha_FA) and log_conf <= math.log(p.alpha_conf):
        return Status.AUTHENTICATED
    if log_fa <= math.log(p.alpha_likely):
        return Status.LIKELY
    return Status.ABSTAIN


def decode_db(
    ev: TournamentEvidence, addresses: object, p: PPWParams
) -> PrivateDecision:
    """Decode the private address over the owner's DB (D:L290, §11.1).

    The record maximizing `S(a)` (ties to the lowest row) is accepted iff
    `N p <= alpha_FA` and the record-confusion bound `<= alpha_conf`. The
    confusion bound is per candidate: empirically conservative, not a
    proven level (spec E3).

    Args:
        ev: Evidence under the owner's keys.
        addresses: (N,) unique 32-bit record addresses; revoked records
            must stay in (spec E3).
        p: Parameters (levels).

    Returns:
        The decision.
    """
    tables = _private_tables_checked(ev)
    addr, by = _db(addresses)
    scores = tables[np.arange(ADDRESS_BYTES)[None, :], by].sum(axis=1)
    row = int(np.argmax(scores))
    log_p = _bytes_log_p(ev, tables, by[row], _ALL_BYTES)
    log_fa = log_bonferroni(log_p, int(addr.size))
    log_conf = _confusion_log_p(ev, tables, by, row)
    return PrivateDecision(
        _status(log_fa, log_conf, p),
        int(addr[row]),
        row,
        log_p,
        log_fa,
        log_conf,
    )


def decode_blind(
    ev: TournamentEvidence, addresses: object, p: PPWParams
) -> PrivateDecision:
    """Decode the address blindly over all 2^32, then look it up (§11.1).

    Per-byte argmax (ties to the lowest value) with the foreign bound
    `2^32 p`; an address outside the DB is INVALID. A hit gets the same
    record-confusion guard and levels as `decode_db`. [novel: the
    confusion guard on hits]

    Args:
        ev: Evidence under the owner's keys.
        addresses: (N,) unique 32-bit record addresses.
        p: Parameters (levels).

    Returns:
        The decision.
    """
    tables = _private_tables_checked(ev)
    addr, by = _db(addresses)
    best = tables.argmax(axis=1)
    decoded = sum(int(v) << (8 * j) for j, v in enumerate(best))
    log_p = _bytes_log_p(ev, tables, best, _ALL_BYTES)
    log_fa = log_bonferroni(log_p, BLIND_HYPOTHESES)
    hit = np.flatnonzero(addr == np.uint64(decoded))
    if not hit.size:
        return PrivateDecision(
            Status.INVALID, decoded, None, log_p, log_fa, 0.0
        )
    row = int(hit[0])
    log_conf = _confusion_log_p(ev, tables, by, row)
    return PrivateDecision(
        _status(log_fa, log_conf, p), decoded, row, log_p, log_fa, log_conf
    )
