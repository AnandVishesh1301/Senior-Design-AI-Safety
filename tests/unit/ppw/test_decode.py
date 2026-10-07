from __future__ import annotations

import dataclasses
import math
from typing import NamedTuple

import numpy as np
import pytest

from senior_design_ai_safety.ppw import decode as D
from senior_design_ai_safety.ppw import keys as K
from senior_design_ai_safety.ppw import sampler as S
from senior_design_ai_safety.ppw.codeword import build_index
from senior_design_ai_safety.ppw.decode_private import (
    Statistic,
    Status,
    decode_index,
)
from senior_design_ai_safety.ppw.org_token import (
    VerificationService,
    VerificationStatus,
    issue_token,
    issuer_key_pair,
)
from senior_design_ai_safety.ppw.params import PPWParams
from senior_design_ai_safety.ppw.prf import slot_uniforms
from senior_design_ai_safety.ppw.slots import eta_chunk, plan_slots
from senior_design_ai_safety.ppw.stats import (
    log_p_dual,
    lr_coefficients,
    match_weights,
    scan_windows,
)

MASTER = bytes(range(32))
P16 = PPWParams()
P12 = PPWParams(K=4, width=12)
N_RECORDS = 1000
ROW = 321
LOG10 = math.log(10)


class Msg(NamedTuple):
    tokens: list[int]
    scoring: D.ScoringInputs
    state: S.SamplerState | None


def _keys(role=K.Role.RECIPIENT, mode=K.OrgMode.SHARED, member=None):
    return K.keyset_keyring(MASTER, 0, role, mode, member=member)


def _msg(
    keys: K.KeyRing,
    p: PPWParams,
    address: int,
    seed: int,
    n: int = 150,
    watermark: bool = True,
    session: S.Session | None = None,
    payload: int | None = None,
    top: bool = True,
) -> Msg:
    rng = np.random.default_rng(seed)
    state = None
    if watermark:
        kw = {"session": session} if session else {}
        if not session:
            kw["nu_P"] = int(rng.integers(2**p.k_P))
            kw["nu_O"] = int(rng.integers(2**p.k_O))
        state = S.start_message(
            keys,
            p,
            address,
            np.random.default_rng([seed, 1]),
            org_payload=payload,
            **kw,
        )
    tokens, probs, ids = [], [], []
    for _ in range(n):
        pr = rng.dirichlet(np.full(100, 0.04))
        x = rng.choice(2**31, 100, replace=False)
        if watermark:
            S.sample_step(pr, state, x)
        else:
            tokens.append(int(x[rng.choice(100, p=pr / pr.sum())]))
        probs.append(pr)
        ids.append(x)
    tokens = state.tokens if watermark else tokens
    sc = D.scoring_from_probs(tokens, probs, ids, k=p.match_top)
    if not top:
        sc = D.ScoringInputs(sc.p_obs)
    return Msg(list(tokens), sc, state)


@pytest.fixture(scope="module")
def addrs() -> np.ndarray:
    return np.random.default_rng(7).choice(2**32, N_RECORDS, replace=False)


@pytest.fixture(scope="module")
def dix16(addrs):
    return decode_index(build_index(addrs, _keys(), P16), P16)


@pytest.fixture(scope="module")
def dix12(addrs):
    return decode_index(build_index(addrs, _keys(), P12), P12)


@pytest.fixture(scope="module")
def owner16(addrs) -> Msg:
    return _msg(_keys(), P16, int(addrs[ROW]), 5)


@pytest.fixture(scope="module")
def owner12(addrs) -> Msg:
    return _msg(_keys(), P12, int(addrs[ROW]), 5)


# --- scoring inputs and evidence --------------------------------------------


def test_scoring_from_probs_normalizes_and_breaks_ties_to_lowest_id() -> None:
    probs = [np.array([0.2, 0.6, 0.2]) * 2, np.array([0.5, 0.25, 0.25])]
    ids = [np.array([10, 11, 12]), np.array([7, 9, 3])]
    sc = D.scoring_from_probs([12, 3], probs, ids, k=2)
    np.testing.assert_allclose(sc.p_obs, [0.2, 0.25])
    np.testing.assert_array_equal(sc.top_ids, [[10, 11], [3, 7]])
    np.testing.assert_allclose(sc.top_p, [[0.2, 0.6], [0.25, 0.5]])
    with pytest.raises(ValueError, match="not in its ids"):
        D.scoring_from_probs([99, 3], probs, ids, k=2)
    with pytest.raises(ValueError, match="need >= 4"):
        D.scoring_from_probs([12, 3], probs, ids, k=4)


@pytest.mark.parametrize(
    ("kw", "msg"),
    [
        ({"p_obs": np.array([1.5])}, "<= 1"),
        ({"p_obs": np.array([np.nan])}, "finite"),
        ({"p_obs": np.ones(2), "top_ids": np.ones((2, 3), int)}, "together"),
        (
            {
                "p_obs": np.ones(2),
                "top_ids": np.ones((1, 3), int),
                "top_p": np.ones((1, 3)),
            },
            r"\(T, k\)",
        ),
    ],
)
def test_scoring_inputs_invalid_raise(kw, msg) -> None:
    with pytest.raises(ValueError, match=msg):
        D.ScoringInputs(**kw)


def test_extract_evidence_matches_plan_and_scoring(owner12) -> None:
    keys = _keys()
    ev = D.extract_evidence(owner12.tokens, keys, P12, owner12.scoring)
    plan = plan_slots(owner12.tokens, keys, P12)
    np.testing.assert_array_equal(ev.pos, plan.pos)
    np.testing.assert_array_equal(ev.layer, plan.layer)
    np.testing.assert_array_equal(ev.chunk, plan.chunk)
    np.testing.assert_array_equal(ev.token, np.array(owner12.tokens)[plan.pos])
    np.testing.assert_array_equal(
        ev.a, lr_coefficients(owner12.scoring.p_obs[plan.pos])
    )
    np.testing.assert_array_equal(ev.w, match_weights(ev.pi, 0.9))
    for c, x in zip(ev.cands, ev.token, strict=True):
        assert c.ids[c.obs] == x and math.isclose(c.q.sum(), 1.0)


def test_extract_evidence_shared_seen_dedups_across_messages(owner12) -> None:
    keys, seen = _keys(), set()
    ev1 = D.extract_evidence(owner12.tokens, keys, P12, None, seen)
    ev2 = D.extract_evidence(owner12.tokens, keys, P12, None, seen)
    assert ev1.n_slots > 100 and ev2.n_slots == 0
    both = D.concat_evidence([ev1, ev1])
    assert both.n_messages == 2
    np.testing.assert_array_equal(np.bincount(both.message), [ev1.n_slots] * 2)
    with pytest.raises(ValueError, match="disagree"):
        D.concat_evidence(
            [
                ev1,
                D.extract_evidence(owner12.tokens, keys, P12, owner12.scoring),
            ]
        )


def test_extract_evidence_scoring_length_mismatch_raises(owner12) -> None:
    with pytest.raises(ValueError, match="covers"):
        D.extract_evidence(owner12.tokens[:-1], _keys(), P12, owner12.scoring)


def test_slot_scores_true_hypothesis_match_race_and_formulas(owner12) -> None:
    keys, st = _keys(), owner12.state
    ev = D.extract_evidence(owner12.tokens, keys, P12, owner12.scoring)
    sel = np.flatnonzero(ev.layer == "P")
    for i in sel[:20]:
        j = int(ev.chunk[i])
        eta = eta_chunk(j, st.private_chunks[j])
        ctx = tuple(int(c) for c in ev.ctx[i])
        u = slot_uniforms(keys.K_P_race, "P", ctx, eta, int(ev.token[i]))
        y = D.slot_scores(ev, i, Statistic.TEXT, keys.K_P_race, "P", eta, P12)
        z = D.slot_scores(ev, i, Statistic.LR, keys.K_P_race, "P", eta, P12)
        s = D.slot_scores(ev, i, Statistic.MATCH, keys.K_P_race, "P", eta, P12)
        assert y == pytest.approx(-math.log1p(-u))
        assert z == pytest.approx(-min(ev.a[i] * -math.log(u), 8.0))
        assert s == ev.w[i]


# --- private end to end -----------------------------------------------------


@pytest.mark.parametrize("stat", ["text", "lr"])
def test_verify_artifact_watermarked_3x16_authenticates_record(
    stat, owner16, dix16, addrs
) -> None:
    r = D.verify_artifact(
        [owner16.tokens],
        _keys(),
        P16,
        stat,
        scoring=[owner16.scoring],
        index=dix16,
    )
    d = r.private.decision
    assert r.private.status is Status.AUTHENTICATED
    assert (d.row, d.address) == (ROW, int(addrs[ROW]))
    assert d.nonces == (owner16.state.nu_P,)
    assert d.log_b_fa <= math.log(1e-9) and d.log_b_conf <= math.log(1e-6)
    assert r.general.accepted and r.n_slots == tuple(
        int(
            (
                D.extract_evidence(owner16.tokens, _keys(), P16).layer == ell
            ).sum()
        )
        for ell in "AOP"
    )
    assert d.log_b_fa == pytest.approx(
        min(0.0, math.log(N_RECORDS * 256) + d.log_p)
    )


@pytest.mark.parametrize("stat", ["match", "dual"])
def test_verify_artifact_watermarked_4x12_match_authenticates_record(
    stat, owner12, dix12
) -> None:
    r = D.verify_artifact(
        [owner12.tokens],
        _keys(),
        P12,
        stat,
        scoring=[owner12.scoring],
        index=dix12,
    )
    d = r.private.decision
    assert r.private.status is Status.AUTHENTICATED
    assert (d.row, d.nonces) == (ROW, (owner12.state.nu_P,))
    assert len(r.private.decodes) == (2 if stat == "dual" else 1)
    if stat == "dual":
        assert d.log_b_fa == pytest.approx(
            min(0.0, math.log(2 * N_RECORDS * 256) + d.log_p)
        )


def test_verify_artifact_aes_prf_authenticates_record(dix12, addrs) -> None:
    p = dataclasses.replace(P12, prf="aes")
    m = _msg(_keys(), p, int(addrs[ROW]), 8, top=False)
    r = D.verify_artifact(
        [m.tokens], _keys(), p, "lr", scoring=[m.scoring], index=dix12
    )
    assert r.private.status is Status.AUTHENTICATED
    assert (r.private.decision.row, r.private.decision.nonces) == (
        ROW,
        (m.state.nu_P,),
    )
    plain = D.verify_artifact(
        [m.tokens], _keys(), P12, "lr", scoring=[m.scoring], index=dix12
    )
    assert plain.private.status is Status.ABSTAIN


def test_verify_artifact_bruteforce_and_ta_identical(owner12, dix12) -> None:
    out = [
        D.verify_artifact(
            [owner12.tokens],
            _keys(),
            P12,
            "lr",
            scoring=[owner12.scoring],
            index=dix12,
            method=m,
        ).private
        for m in ("ta", "bruteforce")
    ]
    assert out[0].decodes == out[1].decodes


def test_verify_artifact_deterministic_except_timings(owner12, dix12) -> None:
    runs = [
        D.verify_artifact(
            [owner12.tokens], _keys(), P12, "text", scoring=None, index=dix12
        )
        for _ in range(2)
    ]
    a, b = (dataclasses.replace(r, timings=()) for r in runs)
    assert a == b
    assert [name for name, _ in runs[0].timings] == [
        "evidence",
        "general",
        "org",
        "private",
        "total",
    ]


def test_verify_artifact_null_text_never_authenticates(dix12, addrs) -> None:
    keys = _keys()
    counts = {"auth": 0, "likely": 0, "general": 0}
    for trial in range(200):
        m = _msg(
            keys, P12, 0, 10_000 + trial, n=100, watermark=False, top=False
        )
        ev = D.extract_evidence(m.tokens, keys, P12, m.scoring)
        for stat in (Statistic.TEXT, Statistic.LR):
            res = D.private_test(ev, keys, dix12, P12, stat)
            counts["auth"] += res.status is Status.AUTHENTICATED
            counts["likely"] += res.status is Status.LIKELY
            counts["general"] += D.general_test(ev, keys, P12, stat).accepted
    assert counts["auth"] == 0
    assert counts["likely"] <= 3 and counts["general"] <= 4


def test_verify_artifact_null_match_never_authenticates(dix12) -> None:
    p = dataclasses.replace(P12, match_top=16)
    keys = _keys()
    for trial in range(12):
        m = _msg(keys, p, 0, 20_000 + trial, n=100, watermark=False)
        r = D.verify_artifact(
            [m.tokens], keys, p, "dual", scoring=[m.scoring], index=dix12
        )
        assert r.private.status is not Status.AUTHENTICATED
        assert r.private.decision.log_b_fa > math.log(1e-3)


def test_colleague_text_passes_org_but_never_private(dix12, addrs) -> None:
    root_r = K.keyset_org_root(MASTER, 0, "R")
    org_r = D.org_verifier(K.OrgMode.SHARED, root_r, [0])
    for seed in (31, 32):
        m = _msg(_keys(K.Role.COLLEAGUE), P12, int(addrs[ROW]), seed)
        r = D.verify_artifact(
            [m.tokens],
            _keys(),
            P12,
            "lr",
            scoring=[m.scoring],
            index=dix12,
            org=org_r,
        )
        assert r.general.accepted and r.org.accepted
        assert r.org.hypothesis == (0, m.state.nu_O)
        assert r.org.n_hypotheses == 16
        assert r.org.log_p == pytest.approx(
            min(0.0, math.log(16) + r.org.log_p_best)
        )
        assert r.private.status is Status.ABSTAIN
        ext = _msg(_keys(K.Role.EXTERNAL), P12, 0, seed + 100)
        rx = D.verify_artifact(
            [ext.tokens], _keys(), P12, "lr", scoring=[ext.scoring], org=org_r
        )
        assert rx.general.accepted and not rx.org.accepted


def test_org_member_mode_names_member_and_counts_hypotheses(addrs) -> None:
    root_r = K.keyset_org_root(MASTER, 0, "R")
    sender = _keys(K.Role.COLLEAGUE, K.OrgMode.MEMBER, member=5)
    m = _msg(sender, P12, int(addrs[1]), 41)
    org = D.org_verifier(K.OrgMode.MEMBER, root_r, [0], members=[3, 5, 9])
    r = D.verify_artifact(
        [m.tokens], _keys(), P12, "lr", scoring=[m.scoring], org=org
    )
    assert r.org.accepted and r.org.hypothesis == (5, 0, m.state.nu_O)
    assert r.org.n_hypotheses == 3 * 16
    with pytest.raises(ValueError, match="epochs"):
        D.verify_artifact(
            [m.tokens],
            _keys(),
            P12,
            "lr",
            scoring=[m.scoring],
            org=D.org_verifier(K.OrgMode.MEMBER, root_r, [0, 1], members=[5]),
        )


@pytest.mark.parametrize(("epochs", "stat"), [((0,), "lr"), ((0, 1), "dual")])
def test_org_token_mode_member_verifies_and_foreign_does_not(
    epochs, stat
) -> None:
    p = dataclasses.replace(P12, epochs_searched=len(epochs), match_top=8)
    root_r = K.keyset_org_root(MASTER, 0, "R")
    sks = {e: issuer_key_pair(root_r, b"org-R", e) for e in epochs}
    tok = issue_token(*sks[0], b"org-R", 0, token_id=0x123456)
    sender = _keys(K.Role.COLLEAGUE, K.OrgMode.TOKEN)
    m = _msg(sender, p, 1, 51, n=300, payload=tok.payload, top=stat == "dual")
    service = VerificationService(
        b"org-R", {e: sk for e, (sk, _) in sks.items()}
    )
    org = D.org_verifier(K.OrgMode.TOKEN, root_r, epochs, service=service)
    r = D.verify_artifact(
        [m.tokens], _keys(), p, stat, scoring=[m.scoring], org=org
    )
    t = r.org_token
    assert t.status is VerificationStatus.MEMBER
    assert (t.candidate.epoch, t.candidate.token_id) == (0, tok.token_id)
    assert t.candidate.tag == tok.tag
    assert t.n_claims <= 64 and t.bound == t.n_claims * 2.0**-32
    root_x = K.keyset_org_root(MASTER, 0, "X")
    sk_x, pk_x = issuer_key_pair(root_x, b"org-X", 0)
    tok_x = issue_token(sk_x, pk_x, b"org-X", 0, token_id=0x654321)
    ext = _keys(K.Role.EXTERNAL, K.OrgMode.TOKEN)
    mx = _msg(ext, p, 1, 52, n=300, payload=tok_x.payload, top=stat == "dual")
    rx = D.verify_artifact(
        [mx.tokens], _keys(), p, stat, scoring=[mx.scoring], org=org
    )
    assert rx.org_token.status is VerificationStatus.NOT_VERIFIED
    assert rx.org_token.n_checked == rx.org_token.n_claims <= 64


# --- accumulation and scan --------------------------------------------------


def test_message_scope_accumulation_joint_authenticates(dix16, addrs) -> None:
    ms = [_msg(_keys(), P16, int(addrs[ROW]), 100 + i, n=40) for i in range(3)]
    r = D.verify_artifact(
        [m.tokens for m in ms],
        _keys(),
        P16,
        "lr",
        scoring=[m.scoring for m in ms],
        index=dix16,
    )
    singles = r.private.message_decodes
    assert len(singles) == 3
    assert all(d.log_b_fa > math.log(1e-9) for d in singles)
    d = r.private.decision
    assert r.private.status is Status.AUTHENTICATED
    assert d.row == ROW and d.nonces == tuple(m.state.nu_P for m in ms)
    assert d.log_b_fa == pytest.approx(
        min(0.0, math.log(N_RECORDS * 256**3) + d.log_p)
    )
    assert sum(d.counts) == (N_RECORDS - 1) * 256**3


def test_session_scope_accumulation_decodes_one_nonce(dix16, addrs) -> None:
    p = dataclasses.replace(P16, nonce_scope="session")
    sess = S.new_session(p, nu_P=99)
    ms = [
        _msg(_keys(), p, int(addrs[ROW]), 400 + i, n=40, session=sess)
        for i in range(3)
    ]
    r = D.verify_artifact(
        [m.tokens for m in ms],
        _keys(),
        p,
        "lr",
        scoring=[m.scoring for m in ms],
        index=dix16,
    )
    d = r.private.decision
    assert r.private.status is Status.AUTHENTICATED
    assert (d.row, d.nonces) == (ROW, (99,)) and not r.private.message_decodes


def test_f1_session_scope_org_test_searches_one_shared_nonce(addrs) -> None:
    p = dataclasses.replace(P12, nonce_scope="session")
    sess = S.new_session(p, nu_P=3, nu_O=7)
    sender = _keys(K.Role.COLLEAGUE)
    ms = [
        _msg(sender, p, int(addrs[ROW]), 700 + i, n=60, session=sess)
        for i in range(3)
    ]
    org_r = D.org_verifier(
        K.OrgMode.SHARED, K.keyset_org_root(MASTER, 0, "R"), [0]
    )
    kw = {"scoring": [m.scoring for m in ms], "org": org_r}
    toks = [m.tokens for m in ms]
    r = D.verify_artifact(toks, _keys(), p, "lr", **kw).org
    assert r.accepted and r.hypothesis == (0, 7)
    assert r.n_hypotheses == 16 * p.epochs_searched
    assert r.log_p == pytest.approx(math.log(16) + r.log_p_best)
    rm = D.verify_artifact(toks, _keys(), P12, "lr", **kw).org
    assert rm.hypothesis == (0, 7, 7, 7) and rm.n_hypotheses == 16**3
    assert rm.log_p_best == pytest.approx(r.log_p_best)
    assert rm.log_p == pytest.approx(r.log_p + 2 * math.log(16))


def test_scan_localizes_owner_span_in_splice(dix12, addrs) -> None:
    keys = _keys()
    f = _msg(keys, P12, 0, 600, watermark=False, top=False)
    o = _msg(keys, P12, int(addrs[ROW]), 601, n=90, top=False)
    tokens = f.tokens + o.tokens
    sc = D.ScoringInputs(np.concatenate([f.scoring.p_obs, o.scoring.p_obs]))
    whole = D.verify_artifact(
        [tokens], keys, P12, "lr", scoring=[sc], index=dix12
    )
    r = D.verify_artifact(
        [tokens], keys, P12, "lr", scoring=[sc], index=dix12, scan=True
    )
    ev = D.extract_evidence(tokens, keys, P12, sc)
    n_foreign = int((ev.pos < len(f.tokens)).sum())
    W = len(scan_windows(ev.n_slots))
    d = r.private.decision
    assert whole.private.status is not Status.AUTHENTICATED
    assert r.private.status is Status.AUTHENTICATED and d.row == ROW
    assert r.private.n_windows == W
    start, end = d.window
    assert end - max(start, n_foreign) >= (end - start) / 2
    assert d.log_weight == pytest.approx(math.log(2 * W))
    assert r.private.decodes[0].log_weight == pytest.approx(math.log(2))
    assert r.general.n_windows == W


def test_general_test_dual_and_short_scan_arithmetic(owner12) -> None:
    keys = _keys()
    ev = D.extract_evidence(owner12.tokens, keys, P12, owner12.scoring)
    lr = D.general_test(ev, keys, P12, "lr")
    match = D.general_test(ev, keys, P12, "match")
    dual = D.general_test(ev, keys, P12, "dual")
    assert lr.log_p == lr.log_p_best and lr.n_hypotheses == 1
    assert dual.log_p == log_p_dual(lr.log_p, match.log_p)
    short = D.extract_evidence(owner12.tokens[:30], keys, P12, None)
    plain = D.general_test(short, keys, P12, "text")
    scanned = D.general_test(short, keys, P12, "text", scan=True)
    assert scanned.n_windows == 0 and scanned.log_p == plain.log_p
    long_scan = D.general_test(ev, keys, P12, "lr", scan=True)
    assert long_scan.n_windows == len(scan_windows(ev.n_slots))
    assert long_scan.log_p <= min(0.0, math.log(2) + lr.log_p)


# --- input validation -------------------------------------------------------


def test_verify_artifact_invalid_inputs_raise(owner12, dix12) -> None:
    keys, t, sc = _keys(), owner12.tokens, owner12.scoring
    with pytest.raises(ValueError, match="at most 3"):
        D.verify_artifact([t[:10]] * 4, keys, P12, "text")
    with pytest.raises(ValueError, match="one ScoringInputs"):
        D.verify_artifact([t, t], keys, P12, "lr", scoring=[sc])
    with pytest.raises(ValueError, match="needs scoring"):
        D.verify_artifact([t], keys, P12, "lr")
    with pytest.raises(ValueError, match="top-k"):
        D.verify_artifact(
            [t], keys, P12, "match", scoring=[D.ScoringInputs(sc.p_obs)]
        )
    with pytest.raises(ValueError, match="single message"):
        D.verify_artifact([t[:50], t[50:]], keys, P12, "text", scan=True)
    with pytest.raises(ValueError, match="does not match"):
        D.verify_artifact([t], keys, P16, "text", index=dix12)
    with pytest.raises(ValueError, match="dual"):
        D.verify_artifact([t], keys, P12, "dual-ish")
    with pytest.raises(ValueError, match="service"):
        D.OrgVerifier(K.OrgMode.TOKEN, {(0,): bytes(32)})
