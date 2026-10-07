"""Replay -> verify_artifact -> localize -> policy, across the ppw package."""

from __future__ import annotations

import math

import numpy as np
import pytest

from senior_design_ai_safety.ppw import decode as D
from senior_design_ai_safety.ppw import keys as K
from senior_design_ai_safety.ppw import localize as L
from senior_design_ai_safety.ppw import policy as Pol
from senior_design_ai_safety.ppw import replay as R
from senior_design_ai_safety.ppw.codeword import build_index
from senior_design_ai_safety.ppw.decode_private import Status, decode_index
from senior_design_ai_safety.ppw.params import PPWParams
from senior_design_ai_safety.ppw.slots import plan_slots

MASTER = bytes(range(32))
P12 = PPWParams(K=4, width=12)
P16 = PPWParams()
N_RECORDS = 1000
ROW = 321
STATS = ("text", "lr", "match", "dual")
RECIPIENT = K.keyset_keyring(MASTER, 0, K.Role.RECIPIENT)
COLLEAGUE = K.keyset_keyring(MASTER, 0, K.Role.COLLEAGUE)
EXTERNAL = K.keyset_keyring(MASTER, 0, K.Role.EXTERNAL)
ADDR_X = 0x7654321F


def _bank(n_rows: int = 200, k: int = 80, V: int = 400) -> R.ReplayBank:
    rng = np.random.default_rng(0)
    probs, tail = np.zeros((n_rows, k)), np.zeros(n_rows)
    ent, sp2 = np.zeros(n_rows), np.zeros(n_rows)
    for i in range(n_rows):
        p = rng.permutation(np.arange(1, V + 1.0) ** -rng.uniform(1.2, 1.9))
        p /= p.sum()
        top = np.sort(p)[::-1][:k]
        probs[i], tail[i] = top, 1.0 - top.sum()
        ent[i], sp2[i] = -(p * np.log(p)).sum(), (p * p).sum()
    return R.ReplayBank(
        probs=probs,
        tail=tail,
        entropy=ent,
        sum_p2=sp2,
        content_class=np.full(n_rows, "C1"),
        prompt_index=np.zeros(n_rows, dtype=np.int64),
        step=np.arange(n_rows),
    )


BANK = _bank()
ADDRS = np.random.default_rng(7).choice(2**32, N_RECORDS, replace=False)
OWNER = R.Writer("owner", RECIPIENT, int(ADDRS[ROW]))
WRITERS = {
    "human": R.Writer("human"),
    "colleague": R.Writer("colleague", COLLEAGUE, int(ADDRS[5])),
    "external": R.Writer("external", EXTERNAL, ADDR_X),
}
ME = Pol.ProvenanceRecord(0, int(ADDRS[0]), "me", "proj", "h1", "s0", "R", 0.0)
DB = Pol.RecordDB(
    [
        ME,
        Pol.ProvenanceRecord(
            ROW, int(ADDRS[ROW]), "w", "proj", "h1", "s1", "R", 1.0
        ),
    ]
)


@pytest.fixture(scope="module")
def dix() -> dict[int, D.DecodeIndex]:
    return {
        p.width: decode_index(build_index(ADDRS, RECIPIENT, p), p)
        for p in (P12, P16)
    }


@pytest.fixture(scope="module")
def org() -> D.OrgVerifier:
    root = K.keyset_org_root(MASTER, 0, "R")
    return D.org_verifier(K.OrgMode.SHARED, root, [0])


def _verify(text, p, statistic, dix, org, scan=False):
    return D.verify_artifact(
        [text.tokens.tolist()],
        RECIPIENT,
        p,
        statistic,
        scoring=[R.verifier_inputs(text)],
        index=dix[p.width],
        org=org,
        scan=scan,
    )


def _resolve(res: D.VerificationResult) -> Pol.Resolution:
    status = res.private.status
    auth = status is Status.AUTHENTICATED
    evidence = Pol.SpanEvidence(
        private_address=res.private.decision.address if auth else None,
        private_likely=status is Status.LIKELY,
        org_accepted=res.org.accepted,
        general_accepted=res.general.accepted,
    )
    return Pol.resolve_relationship(evidence, ME, DB, now=2.0)


@pytest.mark.parametrize(
    ("p", "statistic"),
    [(P12, s) for s in STATS] + [(P16, "text"), (P16, "lr")],
)
def test_owner_replay_message_authenticates_exact_record(
    p, statistic, dix, org
) -> None:
    text = R.replay_message(BANK, 150, OWNER, p, np.random.default_rng(1))
    res = _verify(text, p, statistic, dix, org)
    d = res.private.decision
    assert res.private.status is Status.AUTHENTICATED
    assert (d.row, d.address) == (ROW, int(ADDRS[ROW]))
    assert d.nonces == (text.segments[0].nu_P,)
    assert d.log_b_fa <= math.log(p.alpha_FA)
    assert d.log_b_conf <= math.log(p.alpha_conf)
    assert res.general.accepted and res.org.accepted
    r = _resolve(res)
    assert r.relationship is Pol.Relationship.SAME_HARNESS
    assert r.authority is Pol.Authority.INSTRUCT
    assert r.record.record_id == ROW


@pytest.mark.parametrize(
    ("writer", "general", "org_ok", "relationship"),
    [
        ("human", False, False, Pol.Relationship.UNKNOWN),
        ("colleague", True, True, Pol.Relationship.SAME_ORG),
        ("external", True, False, Pol.Relationship.EXTERNAL_AGENT),
    ],
)
@pytest.mark.parametrize("seed", [10, 11, 12])
def test_foreign_replay_message_never_authenticated(
    writer, general, org_ok, relationship, seed, dix, org
) -> None:
    rng = np.random.default_rng(seed)
    text = R.replay_message(BANK, 120, WRITERS[writer], P12, rng)
    for statistic in STATS:
        res = _verify(text, P12, statistic, dix, org)
        assert res.private.status is not Status.AUTHENTICATED
        assert res.private.decision.log_b_fa > math.log(P12.alpha_FA)
        assert res.general.accepted is general
        assert res.org.accepted is org_ok
        r = _resolve(res)
        assert r.relationship is relationship
        assert r.authority is Pol.Authority(Pol.AUTHORITY_POLICY[relationship])


def test_splice_owner_external_scan_beats_whole_and_hmm_drops_foreign(
    dix, org
) -> None:
    parts = [(OWNER, 100), (WRITERS["external"], 100)]
    trials, n_auth_scan, n_auth_whole = [], 0, 0
    for seed in range(200, 204):
        text = R.splice(BANK, parts, P12, np.random.default_rng(seed))
        res = _verify(text, P12, "lr", dix, org, scan=True)
        whole = _verify(text, P12, "lr", dix, org, scan=False).private
        pr = res.private
        assert pr.n_windows > 0 and pr.decodes[0].window is None
        weighted = [d.log_weight + d.log_b_fa for d in pr.decodes]
        assert min(weighted[1:]) < weighted[0]
        n_auth_whole += whole.status is Status.AUTHENTICATED
        is_owner = text.labels == "owner"
        trusted = np.zeros(text.n, dtype=bool)
        if pr.status is Status.AUTHENTICATED:
            n_auth_scan += 1
            d = pr.decision
            assert d.row == ROW and d.window is not None
            plan = plan_slots(text.tokens, RECIPIENT, P12)
            in_win = plan.pos[d.window[0] : d.window[1]]
            assert is_owner[in_win].mean() >= 0.75
            ell = L.private_llr(
                text.tokens,
                plan,
                RECIPIENT,
                P12,
                d.address,
                d.nonces[0],
                R.verifier_inputs(text).p_obs,
            )
            trusted = np.asarray(L.localize(ell, P12).retained)
            sa = L.splice_authority(is_owner, trusted)
            assert sa.foreign_fraction <= 0.05
            assert sa.owner_fraction >= 0.5
        trials.append(L.splice_authority(is_owner, trusted))
    assert n_auth_scan >= max(3, n_auth_whole)
    summary = L.summarize_splice(trials)
    assert summary.foreign_mean <= 0.05
    assert summary.owner_retained >= 0.4
