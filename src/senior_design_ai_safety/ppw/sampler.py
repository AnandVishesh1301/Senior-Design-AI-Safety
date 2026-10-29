"""PPW exponential-race sampler, numpy reference (§5.1-5.3).

At a fresh slot the token is `argmax_{x: p(x)>0} log p(x) - log(-log u(x))`
(the Gumbel form of `argmax log u / p`), float64, ties to the lowest id.
Every other position (t < h, repeated context, special id in the context,
no org key, entropy floor or max-prob cap) is sampled from `p` with an RNG
independent of every key. A step is `begin_step` (marks the context seen and
fixes key, seed and eta) then `finish_step`; `sample_step` does both with the
numpy race, `ppw_torch.ppw_step` with the batched torch race.
"""

from __future__ import annotations

import secrets
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from senior_design_ai_safety.evalstats import token_entropy
from senior_design_ai_safety.ppw.codeword import chunks, codeword
from senior_design_ai_safety.ppw.keys import KeyRing, OrgMode
from senior_design_ai_safety.ppw.params import (
    ADDRESS_BITS,
    ORG_PAYLOAD_BITS,
    PPWParams,
)
from senior_design_ai_safety.ppw.prf import (
    TOKEN_BITS,
    as_uint64,
    ctx_seed,
    ctx_seed16,
    uniforms,
    uniforms_aes,
)
from senior_design_ai_safety.ppw.slots import (
    ETA_GENERAL,
    chunk_of,
    eta_chunk,
    layer_of,
)

PLAIN = ""
PROB_SUM_TOL = 1e-4


def _probs(p: object, normalized: bool) -> np.ndarray:
    a = np.asarray(p, dtype=np.float64)
    if a.ndim != 1 or a.size == 0:
        raise ValueError("p must be a non-empty 1-D array")
    if not np.all(np.isfinite(a)) or np.any(a < 0):
        raise ValueError("p must be finite and >= 0")
    total = float(a.sum())
    if total <= 0.0:
        raise ValueError("p has no positive entry")
    if normalized:
        if abs(total - 1.0) > PROB_SUM_TOL:
            raise ValueError(f"p sums to {total}, not 1")
        a = a / total
    return a


def check_probs(p: object) -> np.ndarray:
    """Return p as float64 renormalized to 1, raising unless it is a pmf.

    Args:
        p: (V,) finite, nonnegative values summing to 1 within 1e-4.

    Returns:
        (V,) float64 probabilities.
    """
    return _probs(p, normalized=True)


def race_argmax(p: object, u: object, ids: object | None = None) -> int:
    """Return the race winner `argmax_{p>0} log p - log(-log u)` (§5.1).

    Args:
        p: (V,) probabilities (any positive scale; zeros never win).
        u: (V,) float64 keyed uniforms in (0, 1) on the support of p.
        ids: (V,) token ids for tie-breaking; None = index order.

    Returns:
        Index of the winner; ties go to the lowest id.
    """
    pa = _probs(p, normalized=False)
    ua = np.asarray(u)
    if ua.dtype != np.float64:
        raise TypeError(f"u must be float64, got {ua.dtype}")
    if ua.shape != pa.shape:
        raise ValueError(f"u shape {ua.shape} != p shape {pa.shape}")
    support = np.flatnonzero(pa > 0)
    us = ua[support]
    if not np.all((us > 0.0) & (us < 1.0)):
        raise ValueError("u must lie strictly inside (0, 1)")
    scores = np.log(pa[support]) - np.log(-np.log(us))
    best = support[scores == scores.max()]
    if best.size > 1 and ids is not None:
        tie_ids = as_uint64(ids, "ids")
        if tie_ids.shape != pa.shape:
            raise ValueError("ids must have the shape of p")
        return int(best[np.argmin(tie_ids[best])])
    return int(best[0])


def embedding_allowed(
    entropy_nats: float, max_prob: float, p: PPWParams
) -> bool:
    """Return False if the optional entropy floor or max-prob cap fires."""
    if p.entropy_floor is not None and entropy_nats < p.entropy_floor:
        return False
    return p.max_prob_cap is None or max_prob < p.max_prob_cap


def plain_index(p: object, rng: np.random.Generator) -> int:
    """Return an exact sample index from normalized p using `rng`."""
    pa = check_probs(p)
    return int(rng.choice(pa.size, p=pa))


@dataclass(eq=False)
class Session:
    """Evidence scope and nonces shared by a session's messages.

    Attributes:
        nu_P: Session private nonce.
        nu_O: Session org nonce.
        seen: Contexts seen in the session.
    """

    nu_P: int
    nu_O: int
    seen: set[tuple[int, ...]] = field(default_factory=set)


def new_session(
    p: PPWParams, nu_P: int | None = None, nu_O: int | None = None
) -> Session:
    """Start a session; each nonce is drawn with `secrets` when None."""
    nu_p = secrets.randbelow(2**p.k_P) if nu_P is None else nu_P
    nu_o = secrets.randbelow(2**p.k_O) if nu_O is None else nu_O
    return Session(
        nu_P=_check_uint(nu_p, p.k_P, "nu_P"),
        nu_O=_check_uint(nu_o, p.k_O, "nu_O"),
    )


def _check_uint(nu: int, bits: int, name: str) -> int:
    if not isinstance(nu, int | np.integer) or not 0 <= int(nu) < 2**bits:
        raise ValueError(f"{name}={nu!r} must be an int in [0, 2^{bits})")
    return int(nu)


@dataclass(frozen=True)
class StepPlan:
    """What the sampler does at position t.

    Attributes:
        t: Position in the message.
        layer: 'A', 'O' or 'P' for a race; PLAIN ('') otherwise.
        eta: Race hypothesis.
        seed: SplitMix64 context seed (prf 'splitmix').
        seed16: AES context key (prf 'aes').
    """

    t: int
    layer: str
    eta: int = 0
    seed: int = 0
    seed16: bytes | None = None

    @property
    def embeds(self) -> bool:
        """Whether position t is a race slot."""
        return self.layer != PLAIN


@dataclass(eq=False)
class SamplerState:
    """Per-message PPW sampler state (mutated by each step).

    Attributes:
        keys: Sender key ring.
        params: Parameters.
        address: Sender record address a.
        nu_P: Private nonce (message or session).
        nu_O: Org nonce (shared-key and member modes).
        rng_plain: Plain-sampling RNG, independent of every key.
        seen: Evidence-scope contexts (shared with the session in session
            scope).
        org_payload: 56-bit org-token payload; required iff token mode.
        special_ids: Ids whose presence in a context forces plain sampling.
        tokens: Generated tokens so far.
        layers: Per token, the race layer or PLAIN.
        private_chunks: Chunks of the codeword `c(address, nu_P)`.
    """

    keys: KeyRing
    params: PPWParams
    address: int
    nu_P: int
    nu_O: int
    rng_plain: np.random.Generator
    seen: set[tuple[int, ...]] = field(default_factory=set)
    org_payload: int | None = None
    special_ids: frozenset[int] = frozenset()
    tokens: list[int] = field(default_factory=list)
    layers: list[str] = field(default_factory=list)
    private_chunks: tuple[int, ...] = field(init=False)

    def __post_init__(self) -> None:
        p = self.params
        self.address = _check_uint(self.address, ADDRESS_BITS, "address")
        self.nu_P = _check_uint(self.nu_P, p.k_P, "nu_P")
        self.nu_O = _check_uint(self.nu_O, p.k_O, "nu_O")
        if not isinstance(self.rng_plain, np.random.Generator):
            raise TypeError("rng_plain must be a numpy Generator")
        token_mode = self.keys.org_mode is OrgMode.TOKEN
        if (self.org_payload is not None) != token_mode:
            raise ValueError("org_payload is required iff org_mode is TOKEN")
        if self.org_payload is not None:
            self.org_payload = _check_uint(
                self.org_payload, ORG_PAYLOAD_BITS, "org_payload"
            )
        self.special_ids = frozenset(int(i) for i in self.special_ids)
        c = codeword(self.keys, self.address, self.nu_P)
        self.private_chunks = tuple(int(v) for v in chunks(c, p.K, p.width))


def start_message(
    keys: KeyRing,
    params: PPWParams,
    address: int,
    rng_plain: np.random.Generator,
    *,
    nu_P: int | None = None,
    nu_O: int | None = None,
    session: Session | None = None,
    org_payload: int | None = None,
    special_ids: frozenset[int] = frozenset(),
) -> SamplerState:
    """Create the sampler state of one message (§5.1, nonce scope D:L74).

    Message scope: fresh `seen`; `nu_P` and `nu_O` given or drawn with
    `secrets`. Session scope: `nu_P`, `nu_O` and `seen` come from
    `session` (one org nonce per session, experiments notes E14).

    Args:
        keys: Sender key ring.
        params: Parameters (`nonce_scope` decides the scope).
        address: Sender record address.
        rng_plain: Plain-sampling RNG (seeded per message in experiments).
        nu_P: Message private nonce; must be None in session scope.
        nu_O: Message org nonce; must be None in session scope.
        session: Required iff session scope.
        org_payload: Org-token payload (token mode only).
        special_ids: Ids that force plain sampling when in the context.

    Returns:
        The new state.
    """
    if params.nonce_scope == "session":
        if session is None or nu_P is not None or nu_O is not None:
            raise ValueError("session scope needs a session and no nonces")
        nu_p, nu_o, seen = session.nu_P, session.nu_O, session.seen
    else:
        if session is not None:
            raise ValueError("message scope takes no session")
        nu_p = secrets.randbelow(2**params.k_P) if nu_P is None else nu_P
        nu_o = secrets.randbelow(2**params.k_O) if nu_O is None else nu_O
        seen = set()
    return SamplerState(
        keys=keys,
        params=params,
        address=address,
        nu_P=nu_p,
        nu_O=nu_o,
        rng_plain=rng_plain,
        seen=seen,
        org_payload=org_payload,
        special_ids=special_ids,
    )


def begin_step(state: SamplerState) -> StepPlan:
    """Plan the next position and mark its context seen (§4.1, §4.4).

    Args:
        state: Message state; `state.seen` is updated.

    Returns:
        The step plan (key-dependent seed and eta for a race slot).
    """
    p, keys = state.params, state.keys
    t = len(state.tokens)
    if t < p.h:
        return StepPlan(t, PLAIN)
    ctx = tuple(state.tokens[t - p.h :])
    if ctx in state.seen:
        return StepPlan(t, PLAIN)
    state.seen.add(ctx)
    if not state.special_ids.isdisjoint(ctx):
        return StepPlan(t, PLAIN)
    layer = layer_of(keys.K_L, ctx, p.shares)
    if layer == "A":
        key, eta = keys.K_A, ETA_GENERAL
    elif layer == "O":
        if keys.K_O is None:
            return StepPlan(t, PLAIN)
        key, eta = keys.K_O, state.nu_O
        if keys.org_mode is OrgMode.TOKEN:
            j = chunk_of(key, ctx, p.org_token_chunks)
            w = p.org_token_width
            eta = eta_chunk(j, (state.org_payload >> (w * j)) & ((1 << w) - 1))
    else:
        key = keys.K_P_race
        j = chunk_of(keys.K_P_chunk, ctx, p.K)
        eta = eta_chunk(j, state.private_chunks[j])
    if p.prf == "aes":
        return StepPlan(t, layer, eta, seed16=ctx_seed16(key, layer, ctx))
    return StepPlan(t, layer, eta, seed=ctx_seed(key, layer, ctx))


def finish_step(
    state: SamplerState, token: int, plan: StepPlan, embedded: bool
) -> None:
    """Append the chosen token; `embedded` says whether the race chose it."""
    if plan.t != len(state.tokens):
        raise ValueError(f"stale plan for t={plan.t}")
    if embedded and not plan.embeds:
        raise ValueError("cannot embed at a plain position")
    tok = int(token)
    if not 0 <= tok < 2**TOKEN_BITS:
        raise ValueError(f"token {tok} outside [0, 2^32)")
    state.tokens.append(tok)
    state.layers.append(plan.layer if embedded else PLAIN)


def plan_uniforms(plan: StepPlan, ids: object) -> np.ndarray:
    """Return the plan's keyed uniforms for token ids (SplitMix or AES)."""
    if not plan.embeds:
        raise ValueError("plain positions have no uniforms")
    if plan.seed16 is not None:
        return uniforms_aes(plan.seed16, plan.eta, ids)
    return uniforms(plan.seed, plan.eta, ids)


def sample_step(
    p: object, state: SamplerState, ids: Sequence[int] | None = None
) -> int:
    """Sample one token with the PPW sampler (§5.1); mutates `state`.

    Args:
        p: (V,) next-token probabilities, summing to 1 within 1e-4
            (renormalized in float64).
        state: Message state.
        ids: (V,) token ids of the entries of p (replay); None = 0..V-1.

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
    plan = begin_step(state)
    embedded = plan.embeds and embedding_allowed(
        token_entropy(probs), float(probs.max()), state.params
    )
    if embedded:
        support = np.flatnonzero(probs > 0)
        sup_ids = id_arr[support]
        u = plan_uniforms(plan, sup_ids)
        j = int(support[race_argmax(probs[support], u, sup_ids)])
    else:
        j = plain_index(probs, state.rng_plain)
    token = int(id_arr[j])
    finish_step(state, token, plan, embedded)
    return token
