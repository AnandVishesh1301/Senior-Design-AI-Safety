"""PPW artifact verification: evidence, layer tests, private decoding.

Implements the verifier of the PPW draft (spec §6.5, §7, §8.1-8.3,
§9.1, §7.7) on retokenized ids. Pure: scoring-model probabilities come
in as arrays (`ScoringInputs`). Per layer, slots come from
`slots.plan_slots` (first occurrence, prompt skip, special ids) with one
evidence scope across the accumulated messages. Evidence is oriented so
that larger means more watermark: text-only Y, negated clipped LR -Z,
weighted match S.

- General (A): one hypothesis; level `alpha_A`; corrections C_stat
  (2 for dual) and the scan weight.
- Org, shared epoch key or per-member service: the best (key, nonce)
  over every key of `OrgVerifier` and 2^k_O nonces per message;
  Bonferroni `C_stat * n_keys * 2^(k_O k)` at `alpha_O` (§8.1-8.2).
  Session scope: one org nonce for all messages, `C_stat * n_keys *
  2^k_O`.
- Org, anonymous token: per epoch, 4 x 2^14 chunk tables from the
  carrier key; exact k-best payloads (`org_token.list_decode`) go to the
  verification service; at most `org_token_candidates` claims in total
  (spec E6), split evenly across epochs and dual statistics. [novel]
- Private: exact top-1 over `N 2^k_P` hypotheses, B_FA and B_conf, and
  statuses (`decode_private`). Message scope with k <= 3 messages: each
  message is decoded alone; every record any message names at LIKELY or
  better is then tested jointly with each message's best nonce, with
  `B_FA = C_stat N 2^(k_P k) p` (§7.7). Session scope: one nonce, so the
  messages are decoded as one.
- Scan (one message): windows of `stats.scan_windows` over all scored
  slots; A/O use `stats.log_p_scan`; private regions carry weight 2
  (whole) or 2W (window) on both bounds, same region for both (§9.1).
"""

from __future__ import annotations

import math
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np

from senior_design_ai_safety.ppw.decode_private import (
    ChunkTables,
    DecodeIndex,
    PrivateDecode,
    Statistic,
    Status,
    null_log_p,
    private_decode,
    private_status,
)
from senior_design_ai_safety.ppw.keys import (
    KeyRing,
    OrgMode,
    check_key,
    org_carrier_key,
    org_epoch_key,
    org_member_key,
)
from senior_design_ai_safety.ppw.org_token import (
    TokenCandidate,
    VerificationService,
    VerificationStatus,
    list_decode,
    random_tag_acceptance_bound,
    text_digest,
    unpack_payload,
)
from senior_design_ai_safety.ppw.params import PPWParams
from senior_design_ai_safety.ppw.prf import slot_uniforms
from senior_design_ai_safety.ppw.slots import (
    chunk_of,
    eta_chunk,
    plan_slots,
)
from senior_design_ai_safety.ppw.stats import (
    MATCH_TOP,
    PROB_ROUNDING_TOL,
    MatchCandidates,
    log_bonferroni,
    log_p_dual,
    log_p_scan,
    lr_coefficients,
    lr_scores,
    match_candidates,
    match_indicator,
    match_weights,
    scan_windows,
    text_scores,
    top_candidates,
)

MAX_ACCUMULATED = 3
_LOG2 = math.log(2.0)


@dataclass(frozen=True, eq=False)
class ScoringInputs:
    """Scoring-LM outputs at every token position of one message.

    Attributes:
        p_obs: (T,) probability of the observed token, p_hat_t(x_t).
        top_ids: (T, k) most probable token ids of p_hat_t (match), with
            k <= `match_top`; or None.
        top_p: (T, k) their probabilities; or None.
    """

    p_obs: np.ndarray
    top_ids: np.ndarray | None = None
    top_p: np.ndarray | None = None

    def __post_init__(self) -> None:
        p = np.asarray(self.p_obs, dtype=np.float64)
        if p.ndim != 1:
            raise ValueError("p_obs must be 1-D")
        if not np.isfinite(p).all() or (p < 0).any():
            raise ValueError("p_obs must be finite and >= 0")
        if (p > 1.0 + PROB_ROUNDING_TOL).any():
            raise ValueError("p_obs must be <= 1")
        if (self.top_ids is None) != (self.top_p is None):
            raise ValueError("top_ids and top_p go together")
        arrays = [p]
        if self.top_ids is not None:
            ids = np.asarray(self.top_ids)
            tp = np.asarray(self.top_p, dtype=np.float64)
            if ids.dtype.kind not in "iu" or ids.ndim != 2:
                raise ValueError("top_ids must be a 2-D integer array")
            if ids.shape != tp.shape or ids.shape[0] != p.size:
                raise ValueError("top_ids/top_p must be (T, k)")
            if ids.size and ids.min() < 0:
                raise ValueError("token ids must be >= 0")
            ids = ids.astype(np.int64)
            arrays += [ids, tp]
            object.__setattr__(self, "top_ids", ids)
            object.__setattr__(self, "top_p", tp)
        for arr in arrays:
            arr.setflags(write=False)
        object.__setattr__(self, "p_obs", p)


def scoring_from_probs(
    tokens: Sequence[int],
    probs: Sequence[np.ndarray],
    ids: Sequence[np.ndarray] | None = None,
    k: int = MATCH_TOP,
) -> ScoringInputs:
    """Build scoring inputs from per-position distributions (p_hat = p).

    For replay, where the scorer is the generating distribution
    (spec §5.4). Each distribution is renormalized as the sampler does;
    top-k ties at the k-th value go to the lowest token ids, as for real
    text (`stats.top_candidates` over the vocabulary).

    Args:
        tokens: Observed token ids.
        probs: Per position, probabilities over `ids[t]`.
        ids: Per position, the token ids of `probs[t]`; None = 0..V-1.
        k: Candidates per position.

    Returns:
        The scoring inputs.

    Raises:
        ValueError: If lengths differ, an observed token is not exactly
            once in its ids, or a distribution has fewer than k entries.
    """
    n = len(tokens)
    if len(probs) != n or (ids is not None and len(ids) != n):
        raise ValueError("tokens, probs and ids must align")
    p_obs = np.empty(n)
    top_ids = np.empty((n, k), dtype=np.int64)
    top_p = np.empty((n, k))
    for t, x in enumerate(tokens):
        pt = np.asarray(probs[t], dtype=np.float64)
        pt = pt / pt.sum()
        it = np.arange(pt.size) if ids is None else np.asarray(ids[t])
        if pt.size < k or it.shape != pt.shape:
            raise ValueError(f"position {t}: need >= {k} aligned entries")
        hit = np.flatnonzero(it == x)
        if hit.size != 1:
            raise ValueError(f"token {x} at position {t} not in its ids once")
        p_obs[t] = pt[hit[0]]
        by_id = np.argsort(it, kind="stable")
        idx, top_p[t] = top_candidates(pt[by_id], k)
        top_ids[t] = it[by_id[idx]]
    return ScoringInputs(p_obs, top_ids, top_p)


@dataclass(frozen=True, eq=False)
class Evidence:
    """Scored slots of one or more messages, in order (§4.1, §6).

    Attributes:
        message: (n,) message index of each slot.
        pos: (n,) token position in its message.
        ctx: (n, h) context token ids.
        layer: (n,) 'A', 'O' or 'P'.
        chunk: (n,) private chunk index (-1 off P).
        token: (n,) observed token x_t.
        a: (n,) LR coefficients a_t; None without scoring inputs.
        cands: Match candidate set per slot; None without top-k inputs.
        pi: (n,) null match probabilities pi_t; None without cands.
        w: (n,) match weights w_t; None without cands.
        n_messages: Number of messages.
    """

    message: np.ndarray
    pos: np.ndarray
    ctx: np.ndarray
    layer: np.ndarray
    chunk: np.ndarray
    token: np.ndarray
    a: np.ndarray | None
    cands: tuple[MatchCandidates, ...] | None
    pi: np.ndarray | None
    w: np.ndarray | None
    n_messages: int

    @property
    def n_slots(self) -> int:
        """The number of scored slots."""
        return int(self.pos.size)


def extract_evidence(
    tokens: Sequence[int],
    keys: KeyRing,
    p: PPWParams,
    scoring: ScoringInputs | None = None,
    seen: set[tuple[int, ...]] | None = None,
    special_ids: frozenset[int] = frozenset(),
) -> Evidence:
    """Plan the scored slots of a message and attach scoring inputs.

    Args:
        tokens: Retokenized generated ids of one message.
        keys: Verifier key ring (`K_L`, `K_P_chunk`).
        p: Parameters.
        scoring: Scoring-LM outputs for every position, or None (text-only).
        seen: Evidence-scope contexts, updated in place; None = this
            message only.
        special_ids: Ids never scored.

    Returns:
        The evidence of one message.

    Raises:
        ValueError: If scoring inputs do not cover the message or carry
            more than `match_top` candidates.
    """
    plan = plan_slots(tokens, keys, p, seen, special_ids)
    toks = np.asarray(tokens, dtype=np.int64)
    pos = plan.pos
    a = cands = pi = w = None
    if scoring is not None:
        if scoring.p_obs.size != toks.size:
            raise ValueError(
                f"scoring covers {scoring.p_obs.size} positions, message "
                f"has {toks.size}"
            )
        a = lr_coefficients(scoring.p_obs[pos])
        if scoring.top_ids is not None:
            if scoring.top_ids.shape[1] > p.match_top:
                raise ValueError(
                    f"{scoring.top_ids.shape[1]} candidates > match_top"
                )
            cands = tuple(
                match_candidates(
                    scoring.top_ids[t],
                    scoring.top_p[t],
                    int(toks[t]),
                    float(scoring.p_obs[t]),
                )
                for t in pos
            )
            pi = np.array([c.pi for c in cands], dtype=np.float64)
            w = match_weights(pi, p.match_p_cap)
    return Evidence(
        message=np.zeros(pos.size, dtype=np.int64),
        pos=pos,
        ctx=plan.ctx,
        layer=plan.layer,
        chunk=plan.chunk,
        token=toks[pos],
        a=a,
        cands=cands,
        pi=pi,
        w=w,
        n_messages=1,
    )


def concat_evidence(evs: Sequence[Evidence]) -> Evidence:
    """Concatenate evidence of consecutive messages (message ids offset).

    Raises:
        ValueError: If no evidence is given or the messages mix scoring
            inputs.
    """
    if not evs:
        raise ValueError("no evidence")
    for name in ("a", "cands"):
        if len({getattr(ev, name) is None for ev in evs}) > 1:
            raise ValueError(f"messages disagree on having {name}")
    offsets = np.cumsum([0] + [ev.n_messages for ev in evs])

    def cat(name: str) -> np.ndarray | None:
        if getattr(evs[0], name) is None:
            return None
        return np.concatenate([getattr(ev, name) for ev in evs])

    cands = None
    if evs[0].cands is not None:
        cands = tuple(c for ev in evs for c in ev.cands)
    return Evidence(
        message=np.concatenate(
            [
                ev.message + off
                for ev, off in zip(evs, offsets[:-1], strict=True)
            ]
        ),
        pos=cat("pos"),
        ctx=np.concatenate([ev.ctx for ev in evs]),
        layer=cat("layer"),
        chunk=cat("chunk"),
        token=cat("token"),
        a=cat("a"),
        cands=cands,
        pi=cat("pi"),
        w=cat("w"),
        n_messages=int(offsets[-1]),
    )


def _need(ev: Evidence, statistic: Statistic) -> None:
    if statistic is Statistic.LR and ev.a is None:
        raise ValueError("the LR statistic needs scoring inputs (p_obs)")
    if statistic is Statistic.MATCH and ev.cands is None:
        raise ValueError("the match statistic needs top-k scoring inputs")


def slot_scores(
    ev: Evidence,
    i: int,
    statistic: Statistic,
    key: bytes,
    code: str,
    eta: object,
    p: PPWParams,
) -> np.ndarray:
    """Return slot i's evidence under each race hypothesis eta (§6.1-6.3).

    Args:
        ev: Evidence.
        i: Slot index.
        statistic: TEXT (Y), LR (-min(a E, B)) or MATCH (w M).
        key: Layer key.
        code: Context-seed code 'A', 'O' or 'P'.
        eta: Hypotheses (scalar or 1-D array).
        p: Parameters (`prf`, `B`).

    Returns:
        float64 evidence, shape of `eta`.
    """
    _need(ev, statistic)
    ctx = tuple(int(c) for c in ev.ctx[i])
    x = int(ev.token[i])
    if statistic is Statistic.MATCH:
        c = ev.cands[i]
        u = slot_uniforms(key, code, ctx, eta, c.ids, p.prf)
        return ev.w[i] * match_indicator(c.q, c.ids, x, u)
    u = slot_uniforms(key, code, ctx, eta, x, p.prf)
    if statistic is Statistic.TEXT:
        return text_scores(u)
    if statistic is Statistic.LR:
        return -lr_scores(ev.a[i], -np.log(u), p.B)
    raise ValueError(f"no per-slot score for {statistic}")


def _null(
    statistic: Statistic, e: float, ev: Evidence, sel: np.ndarray, B: float
) -> float:
    def pick(arr: np.ndarray | None) -> np.ndarray | None:
        return None if arr is None else arr[sel]

    return null_log_p(
        statistic, e, sel.size, pick(ev.a), pick(ev.pi), pick(ev.w), B
    )


def private_tables(
    ev: Evidence,
    keys: KeyRing,
    p: PPWParams,
    statistic: Statistic,
    slots: np.ndarray | None = None,
) -> ChunkTables:
    """Return the per-chunk private evidence tables over 2^w values (§7.1).

    Slot t's row is its evidence under `eta = (j_t << 32) | v` for every
    chunk value v.

    Args:
        ev: Evidence.
        keys: Owner key ring (`K_P_race`).
        p: Parameters.
        statistic: TEXT, LR or MATCH.
        slots: P slots to tabulate; None = all.

    Returns:
        The chunk tables.
    """
    statistic = Statistic(statistic)
    sel = np.flatnonzero(ev.layer == "P") if slots is None else slots
    sel = np.asarray(sel, dtype=np.int64)
    if (ev.layer[sel] != "P").any():
        raise ValueError("private tables take P slots only")
    values = np.arange(1 << p.width)
    etas = [eta_chunk(j, values) for j in range(p.K)]
    rows = np.empty((sel.size, values.size))
    for r, i in enumerate(sel):
        rows[r] = slot_scores(
            ev, i, statistic, keys.K_P_race, "P", etas[ev.chunk[i]], p
        )
    opt = {}
    if statistic is Statistic.LR:
        opt["a"] = ev.a[sel]
    elif statistic is Statistic.MATCH:
        opt["pi"], opt["w"] = ev.pi[sel], ev.w[sel]
    return ChunkTables(statistic, ev.chunk[sel], rows, p.K, sel, **opt)


@dataclass(frozen=True)
class LayerTest:
    """General (A) or keyed org (O) test of an artifact (§6.5, §8.1-8.2).

    Attributes:
        layer: 'A' or 'O'.
        statistic: Verifier statistic.
        n_slots: Scored slots of the layer.
        log_p_best: Best per-hypothesis whole-artifact log p, uncorrected
            (smaller of LR and match for dual).
        log_p: Corrected log p (statistic, hypotheses, scan).
        accepted: `log_p <= log(alpha)` at the layer's level.
        hypothesis: Winning key label then one nonce per message (one
            in session scope).
        n_hypotheses: Hypotheses searched (keys x nonces^k; k = 1 in
            session scope).
        n_windows: Scan windows W (0 without scan).
    """

    layer: str
    statistic: Statistic
    n_slots: int
    log_p_best: float
    log_p: float
    accepted: bool
    hypothesis: tuple[int, ...]
    n_hypotheses: int
    n_windows: int


def _windows(ev: Evidence, p: PPWParams, scan: bool) -> list[tuple[int, int]]:
    if not scan:
        return []
    if ev.n_messages != 1:
        raise ValueError("scan applies to a single message")
    return scan_windows(ev.n_slots, p.scan_L0, p.scan_ratio, p.scan_stride_frac)


def _layer_test(
    ev: Evidence,
    layer: str,
    key_map: Mapping[tuple[int, ...], bytes],
    n_eta: int,
    p: PPWParams,
    statistic: Statistic,
    alpha: float,
    scan: bool,
) -> LayerTest:
    sel = np.flatnonzero(ev.layer == layer)
    session = p.nonce_scope == "session"
    group = np.zeros(sel.size, dtype=np.int64) if session else ev.message[sel]
    n_groups = 1 if session else ev.n_messages
    labels = list(key_map)
    eta = np.arange(n_eta, dtype=np.uint64)
    n_hyp = len(labels) * n_eta**n_groups
    regions = [None, *_windows(ev, p, scan)]
    lp = np.zeros((len(regions), len(statistic.components)))
    best_raw, best_hyp, best_corr = 0.0, (), math.inf
    for c, comp in enumerate(statistic.components):
        S = np.zeros((len(labels), sel.size, n_eta))
        for li, label in enumerate(labels):
            for r, i in enumerate(sel):
                S[li, r] = slot_scores(
                    ev, i, comp, key_map[label], layer, eta, p
                )
        for g, region in enumerate(regions):
            m = np.ones(sel.size, dtype=bool)
            if region is not None:
                m = (sel >= region[0]) & (sel < region[1])
            e = np.zeros(len(labels))
            nus = np.zeros((len(labels), n_groups), dtype=np.int64)
            for k in range(n_groups):
                tot = S[:, m & (group == k), :].sum(axis=1)
                nus[:, k] = np.argmax(tot, axis=1)
                e = e + tot[np.arange(len(labels)), nus[:, k]]
            li = int(np.argmax(e))
            raw = _null(comp, float(e[li]), ev, sel[m], p.B)
            lp[g, c] = log_bonferroni(raw, n_hyp)
            if region is None and lp[g, c] < best_corr:
                best_corr, best_raw = lp[g, c], raw
                best_hyp = labels[li] + tuple(int(v) for v in nus[li])
    if statistic is Statistic.DUAL:
        per_region = [log_p_dual(row[0], row[1]) for row in lp]
    else:
        per_region = list(lp[:, 0])
    log_p = log_p_scan(per_region[0], per_region[1:]) if scan else per_region[0]
    return LayerTest(
        layer=layer,
        statistic=statistic,
        n_slots=int(sel.size),
        log_p_best=float(best_raw),
        log_p=float(log_p),
        accepted=bool(log_p <= math.log(alpha)),
        hypothesis=best_hyp,
        n_hypotheses=n_hyp,
        n_windows=len(regions) - 1,
    )


def general_test(
    ev: Evidence,
    keys: KeyRing,
    p: PPWParams,
    statistic: Statistic,
    scan: bool = False,
) -> LayerTest:
    """Test the general (A) layer at `alpha_A` (one hypothesis, eta = 0).

    Args:
        ev: Evidence (one or more messages, pooled).
        keys: Key ring holding the shared general key `K_A`.
        p: Parameters.
        statistic: Verifier statistic.
        scan: Apply the multiscale scan (one message).

    Returns:
        The layer test.
    """
    statistic = Statistic(statistic)
    return _layer_test(
        ev, "A", {(): keys.K_A}, 1, p, statistic, p.alpha_A, scan
    )


@dataclass(frozen=True, eq=False)
class OrgVerifier:
    """A recipient's org-membership verification setup (§8).

    Attributes:
        mode: SHARED (keys by (epoch,)), MEMBER (by (member, epoch)) or
            TOKEN (carrier keys by (epoch,)).
        keys: Hypothesis label -> 32-byte O-slot key.
        service: Token-mode verification service (TOKEN only); its
            spent-token registry is updated by each verification.
    """

    mode: OrgMode
    keys: Mapping[tuple[int, ...], bytes]
    service: VerificationService | None = None

    def __post_init__(self) -> None:
        mode = OrgMode(self.mode)
        if not self.keys:
            raise ValueError("no org keys")
        width = 2 if mode is OrgMode.MEMBER else 1
        for label, key in self.keys.items():
            if len(label) != width:
                raise ValueError(f"{mode} labels have {width} entries")
            check_key(key, "org key")
        if (self.service is not None) != (mode is OrgMode.TOKEN):
            raise ValueError("a service is required iff mode is TOKEN")
        object.__setattr__(self, "mode", mode)
        object.__setattr__(self, "keys", MappingProxyType(dict(self.keys)))

    @property
    def epochs(self) -> tuple[int, ...]:
        """The distinct epochs searched."""
        return tuple(sorted({label[-1] for label in self.keys}))


def org_verifier(
    mode: OrgMode,
    org_root: bytes,
    epochs: Sequence[int],
    members: Sequence[int] = (),
    service: VerificationService | None = None,
) -> OrgVerifier:
    """Derive an org verifier from the org root key (§3.1, §8).

    Args:
        mode: SHARED, MEMBER or TOKEN.
        org_root: Org root key `K_O^root`.
        epochs: Epochs searched.
        members: Active members (MEMBER only).
        service: Verification service (TOKEN only).

    Returns:
        The org verifier.
    """
    mode = OrgMode(mode)
    if not epochs:
        raise ValueError("epochs must be non-empty")
    if bool(members) != (mode is OrgMode.MEMBER):
        raise ValueError("members are required iff mode is MEMBER")
    if mode is OrgMode.SHARED:
        keys = {(e,): org_epoch_key(org_root, e) for e in epochs}
    elif mode is OrgMode.MEMBER:
        keys = {
            (m, e): org_member_key(org_root, m, e)
            for m in members
            for e in epochs
        }
    else:
        keys = {(e,): org_carrier_key(org_root, e) for e in epochs}
    return OrgVerifier(mode, keys, service)


def org_keyed_test(
    ev: Evidence,
    org: OrgVerifier,
    p: PPWParams,
    statistic: Statistic,
    scan: bool = False,
) -> LayerTest:
    """Test the O layer in shared-key or member mode at `alpha_O`.

    Args:
        ev: Evidence (messages pooled; one nonce per message, one per
            session in session scope).
        org: SHARED or MEMBER org verifier.
        p: Parameters.
        statistic: Verifier statistic.
        scan: Apply the multiscale scan (one message).

    Returns:
        The layer test.
    """
    if org.mode is OrgMode.TOKEN:
        raise ValueError("token mode uses org_token_test")
    return _layer_test(
        ev, "O", org.keys, 2**p.k_O, p, Statistic(statistic), p.alpha_O, scan
    )


@dataclass(frozen=True)
class OrgTokenTest:
    """Anonymous-token org verification of one message (§8.3).

    Attributes:
        status: MEMBER, NOT_VERIFIED or REPLAY.
        candidate: The claim whose tag verified.
        n_slots: O slots of the message.
        n_claims: Claims sent to the service.
        n_checked: Tag checks the service performed.
        bound: Random-tag acceptance bound, `n_claims 2^-32`.
    """

    status: VerificationStatus
    candidate: TokenCandidate | None
    n_slots: int
    n_claims: int
    n_checked: int
    bound: float


def org_token_test(
    ev: Evidence,
    tokens: Sequence[int],
    org: OrgVerifier,
    p: PPWParams,
    statistic: Statistic,
) -> OrgTokenTest:
    """List-decode the org-token payload and query the service (§8.3).

    Per epoch, slot t's chunk is `chunk_of(K_Oc^e, ctx, 4)` and its row
    is its evidence under `eta = (j << 32) | v` for all 2^14 values.

    Args:
        ev: Evidence of one message.
        tokens: The message's token ids (registry digest).
        org: TOKEN org verifier.
        p: Parameters (`org_token_*`).
        statistic: Verifier statistic (DUAL splits the claims).

    Returns:
        The service verdict.
    """
    statistic = Statistic(statistic)
    if org.mode is not OrgMode.TOKEN or ev.n_messages != 1:
        raise ValueError("token mode verifies one message with a TOKEN org")
    sel = np.flatnonzero(ev.layer == "O")
    comps = statistic.components
    budget = p.org_token_candidates // (len(org.epochs) * len(comps))
    if budget < 1:
        raise ValueError("org_token_candidates too small for the search")
    if not sel.size:
        return OrgTokenTest(VerificationStatus.NOT_VERIFIED, None, 0, 0, 0, 0)
    n_chunks, size = p.org_token_chunks, 1 << p.org_token_width
    values = np.arange(size)
    lists = []
    for e in org.epochs:
        key = org.keys[(e,)]
        js = [
            chunk_of(key, tuple(int(c) for c in ev.ctx[i]), n_chunks)
            for i in sel
        ]
        for comp in comps:
            T = np.zeros((n_chunks, size))
            for i, j in zip(sel, js, strict=True):
                T[j] += slot_scores(
                    ev, i, comp, key, "O", eta_chunk(j, values), p
                )
            lists.append(
                [
                    TokenCandidate(e, *unpack_payload(c.payload))
                    for c in list_decode(T, budget)
                ]
            )
    claims = list(
        dict.fromkeys(c for rank in zip(*lists, strict=True) for c in rank)
    )
    res = org.service.verify(claims, text_digest(tokens))
    return OrgTokenTest(
        status=res.status,
        candidate=res.candidate,
        n_slots=int(sel.size),
        n_claims=len(claims),
        n_checked=res.n_checked,
        bound=random_tag_acceptance_bound(len(claims)),
    )


@dataclass(frozen=True)
class PrivateResult:
    """Private (owner) verification of an artifact (§7.5, §7.7, §9.1).

    Attributes:
        status: AUTHENTICATED, LIKELY or ABSTAIN.
        decision: Decode behind the status (for ABSTAIN, the best one, as
            a diagnostic); None without slots or on a conflict.
        decodes: Decodes the status was decided on (regions x
            statistics, or joint decodes for accumulated messages).
        message_decodes: Single-message decodes behind the joint tests.
        n_windows: Scan windows W.
        conflict: Authenticated decodes named different records in
            overlapping regions.
    """

    status: Status
    decision: PrivateDecode | None
    decodes: tuple[PrivateDecode, ...]
    message_decodes: tuple[PrivateDecode, ...]
    n_windows: int
    conflict: bool


def private_test(
    ev: Evidence,
    keys: KeyRing,
    dix: DecodeIndex,
    p: PPWParams,
    statistic: Statistic,
    scan: bool = False,
    method: str = "ta",
) -> PrivateResult:
    """Decode the private layer and decide its status (§7, §7.7, §9.1).

    Args:
        ev: Evidence (messages pooled; `p.nonce_scope` decides whether
            messages share one nonce).
        keys: Owner key ring.
        dix: Owner decode index.
        p: Parameters.
        statistic: Verifier statistic (DUAL: decode LR and match
            separately, both bounds doubled).
        scan: Decode every scan window too (one message).
        method: 'ta' or 'bruteforce'.

    Returns:
        The private result.
    """
    statistic = Statistic(statistic)
    comps, c_stat = statistic.components, statistic.c_stat
    if (dix.n_chunks, dix.width, dix.n_nonces) != (p.K, p.width, 2**p.k_P):
        raise ValueError("decode index does not match the parameters")
    tabs = {comp: private_tables(ev, keys, p, comp) for comp in comps}
    windows = _windows(ev, p, scan)
    joint = p.nonce_scope == "message" and ev.n_messages > 1
    message_decodes: list[PrivateDecode] = []
    decodes: list[PrivateDecode] = []
    if joint:
        if ev.n_messages > MAX_ACCUMULATED:
            raise ValueError(f"accumulate at most {MAX_ACCUMULATED} messages")
        parts = {
            comp: [
                t.subset(ev.message[t.slots] == k) for k in range(ev.n_messages)
            ]
            for comp, t in tabs.items()
        }
        for comp in comps:
            for part in parts[comp]:
                message_decodes.append(
                    private_decode([part], dix, c_stat, method=method, B=p.B)
                )
        likely = math.log(p.alpha_likely)
        rows = sorted(
            {
                d.row
                for d in message_decodes
                if d.row is not None and d.log_b_fa <= likely
            }
        )
        for comp in comps:
            for row in rows:
                decodes.append(
                    private_decode(parts[comp], dix, c_stat, row=row, B=p.B)
                )
    else:
        log_w = (
            [_LOG2] + [math.log(2 * len(windows))] * len(windows)
            if windows
            else [0.0]
        )
        for region, lw in zip([None, *windows], log_w, strict=True):
            for comp in comps:
                t = tabs[comp]
                if region is not None:
                    t = t.subset((t.slots >= region[0]) & (t.slots < region[1]))
                decodes.append(
                    private_decode(
                        [t],
                        dix,
                        c_stat,
                        window=region,
                        log_weight=lw,
                        method=method,
                        B=p.B,
                    )
                )
    status, best, conflict = private_status(decodes, p)
    return PrivateResult(
        status=status,
        decision=None if best is None else decodes[best],
        decodes=tuple(decodes),
        message_decodes=tuple(message_decodes),
        n_windows=len(windows),
        conflict=conflict,
    )


@dataclass(frozen=True)
class VerificationResult:
    """Verification of one artifact (one message or up to 3 accumulated).

    Attributes:
        statistic: Verifier statistic.
        n_messages: Messages verified.
        n_tokens: Tokens over all messages.
        n_slots: Scored slots per layer (A, O, P).
        general: General-layer test.
        org: Shared-key or member org test; None without one.
        org_token: Anonymous-token org test; None without one.
        private: Private result; None without an owner index.
        timings: (stage, seconds) pairs.
    """

    statistic: Statistic
    n_messages: int
    n_tokens: int
    n_slots: tuple[int, int, int]
    general: LayerTest
    org: LayerTest | None
    org_token: OrgTokenTest | None
    private: PrivateResult | None
    timings: tuple[tuple[str, float], ...]


def verify_artifact(
    messages: Sequence[Sequence[int]],
    keys: KeyRing,
    p: PPWParams,
    statistic: Statistic | str,
    *,
    scoring: Sequence[ScoringInputs] | None = None,
    index: DecodeIndex | None = None,
    org: OrgVerifier | None = None,
    scan: bool = False,
    special_ids: frozenset[int] = frozenset(),
    method: str = "ta",
) -> VerificationResult:
    """Verify an artifact under every layer the verifier holds keys for.

    One evidence scope spans the messages (cross-message dedup, D:L74).
    Measured on tars (one CPU thread, node load ~570 on 255 cores): a
    150-token replay message (~70 P slots), N = 1e5, k_P = 8, 3x16,
    takes 0.17-0.21 s with LR and 0.21-0.42 s with text-only, watermarked
    or not (tables ~3 ms per P slot, TA 20-70 ms, competitor counts
    ~1 ms); brute-force decoding alone takes 0.2-0.5 s; match tables
    cost ~125 ms per P slot (2^16 x 65 uniforms).

    Args:
        messages: Retokenized generated ids per message (1 to 3 in
            message scope).
        keys: Verifier key ring (general key, layer key, owner keys).
        p: Parameters.
        statistic: TEXT, LR, MATCH or DUAL.
        scoring: Scoring inputs per message (LR, match, dual).
        index: Owner decode index; None skips the private layer.
        org: Org verifier; None skips the org layer.
        scan: Multiscale scan (one message).
        special_ids: Ids never scored.
        method: Private decoder, 'ta' or 'bruteforce' (audits).

    Returns:
        The verification result.

    Raises:
        ValueError: If inputs are inconsistent with each other or `p`.
    """
    t0 = time.perf_counter()
    statistic = Statistic(statistic)
    if not messages:
        raise ValueError("no messages")
    if p.nonce_scope == "message" and len(messages) > MAX_ACCUMULATED:
        raise ValueError(f"accumulate at most {MAX_ACCUMULATED} messages")
    if scoring is not None and len(scoring) != len(messages):
        raise ValueError("one ScoringInputs per message")
    if org is not None and len(org.epochs) != p.epochs_searched:
        raise ValueError(
            f"org searches {len(org.epochs)} epochs, params say "
            f"{p.epochs_searched}"
        )
    token_mode = org is not None and org.mode is OrgMode.TOKEN
    if token_mode and len(messages) != 1:
        raise ValueError("token mode verifies one message")
    seen: set[tuple[int, ...]] = set()
    evs = [
        extract_evidence(
            m,
            keys,
            p,
            None if scoring is None else scoring[i],
            seen,
            special_ids,
        )
        for i, m in enumerate(messages)
    ]
    ev = concat_evidence(evs)
    for comp in statistic.components:
        _need(ev, comp)
    t1 = time.perf_counter()
    timings = [("evidence", t1 - t0)]
    general = general_test(ev, keys, p, statistic, scan)
    t2 = time.perf_counter()
    timings.append(("general", t2 - t1))
    org_res = token_res = None
    if token_mode:
        token_res = org_token_test(ev, messages[0], org, p, statistic)
    elif org is not None:
        org_res = org_keyed_test(ev, org, p, statistic, scan)
    t3 = time.perf_counter()
    timings.append(("org", t3 - t2))
    private = None
    if index is not None:
        private = private_test(ev, keys, index, p, statistic, scan, method)
    t4 = time.perf_counter()
    timings += [("private", t4 - t3), ("total", t4 - t0)]
    return VerificationResult(
        statistic=statistic,
        n_messages=len(messages),
        n_tokens=sum(len(m) for m in messages),
        n_slots=tuple(int((ev.layer == ell).sum()) for ell in "AOP"),
        general=general,
        org=org_res,
        org_token=token_res,
        private=private,
        timings=tuple(timings),
    )
