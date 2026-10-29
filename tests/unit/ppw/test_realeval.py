from __future__ import annotations

import math

import numpy as np
import pytest

from senior_design_ai_safety.ppw import realeval as RE
from senior_design_ai_safety.ppw import sampler as S
from senior_design_ai_safety.ppw import tournament as T
from senior_design_ai_safety.ppw.codeword import build_synthetic_index
from senior_design_ai_safety.ppw.decode import (
    extract_evidence,
    org_verifier,
    verify_artifact,
)
from senior_design_ai_safety.ppw.decode_private import Status, decode_index
from senior_design_ai_safety.ppw.edits import unigram_from_counts
from senior_design_ai_safety.ppw.keys import (
    OrgMode,
    Role,
    keyset_keyring,
    keyset_org_root,
)
from senior_design_ai_safety.ppw.params import PPWParams
from senior_design_ai_safety.ppw.policy import Relationship
from senior_design_ai_safety.ppw.scaling import assign_sequences

MASTER = bytes(range(32))
REV = "0123456789abcdef0123456789abcdef01234567"
V = 300
N_DB = 512
P16 = PPWParams()
UNIGRAM = unigram_from_counts({"alpha": 5, "beta": 3, "gamma": 2, "delta": 1})


def _exp(**over) -> dict:
    raw = {
        "experiment": "E03",
        "table": "tab:real",
        "regime": "real",
        "codeword": "4x12",
        "verifiers": ["lr", "text"],
        "lengths": [50, 100],
        "prefixes": ["generic", "true"],
        "models": ["qwen25_05b"],
        "seed": 3,
    }
    return {**raw, **over}


def _gen(**over) -> dict:
    raw = {
        "gen_id": "E03/0",
        "trial": 0,
        "model_key": "qwen25_05b",
        "model_revision": REV,
        "prompt_id": "C1-01",
        "content_class": "C1",
        "sampler": "ppw",
        "sender": "recipient",
        "keyset": 0,
        "true_record": 7,
        "nonce_P": 3,
        "nonce_O": 1,
        "gen_token_ids": [5, 6, 7, 8],
    }
    return {**raw, **over}


# --- configs and generation rows ---------------------------------------------


def test_parse_real_experiment_defaults_and_params() -> None:
    exp = RE.parse_real_experiment({**_exp(), "max_new_tokens": 200})
    assert (exp.k_P, exp.h, exp.N, exp.keysets) == (8, 2, 100_000, 20)
    assert exp.shares == (0.25, 0.25, 0.5)
    assert (exp.params.K, exp.params.width) == (4, 12)
    assert exp.generations == "E03" and exp.scopes == ("message",)
    assert exp.scored and not exp.needs_topk
    assert exp.score_prefixes == ("generic", "true")
    assert exp.extra_keys == ("max_new_tokens",)
    assert exp.openings == 100 and exp.tournament is None


def test_parse_real_experiment_variants() -> None:
    exp = RE.parse_real_experiment(
        _exp(
            experiment="E04",
            shares=[0.2, 0.2, 0.6],
            k_P=4,
            verifiers=["dual"],
            edits={"kind": "word", "rates": [0, 0.05]},
            tournament={"n_A": 2, "n_O": 3, "n_P": 20},
            analyses=["match_win"],
            generations="E03",
        )
    )
    assert exp.params.shares == (0.2, 0.2, 0.6) and exp.params.k_P == 4
    assert exp.edit_rates == (0.0, 0.05) and exp.needs_topk
    assert exp.tournament == T.TournamentConfig(2, 3, 20)
    assert exp.generations == "E03"
    unscored = RE.parse_real_experiment(_exp(verifiers=["text"], prefixes=[]))
    assert not unscored.scored
    assert unscored.score_prefixes == (RE.NO_PREFIX,)


@pytest.mark.parametrize(
    ("over", "match"),
    [
        ({"regime": "replay"}, "regime"),
        ({"codeword": "2x24"}, "codeword"),
        ({"verifiers": ["lr", "lr"]}, "verifiers"),
        ({"verifiers": ["fancy"]}, "verifiers"),
        ({"prefixes": ["system"]}, "prefixes"),
        ({"prefixes": []}, "prefix"),
        ({"edits": {"kind": "tokens", "rates": [0.1]}}, "edits"),
        ({"edits": {"kind": "word", "rates": [1.5]}}, "edit rates"),
        ({"lengths": [100, 50]}, "increase"),
        ({"models": []}, "models"),
        ({"shares": [0.5, 0.5, 0.5]}, "sum"),
        ({"analyses": ["perplexity"]}, "analyses"),
    ],
)
def test_parse_real_experiment_invalid_raises(over, match) -> None:
    with pytest.raises(ValueError, match=match):
        RE.parse_real_experiment(_exp(**over))


def test_parse_generation_kinds_and_defaults() -> None:
    g = RE.parse_generation({**_gen(), "hit_eos": True})
    assert (g.member, g.turn_idx, g.nonce_scope) == (0, 0, "message")
    assert g.unit == "E03/0" and g.gen_token_ids == (5, 6, 7, 8)
    plain = RE.parse_generation(
        _gen(
            sampler="plain",
            sender=None,
            true_record=None,
            nonce_P=None,
            nonce_O=None,
            entropy=[0.1, 0.2, 0.3, 0.4],
        )
    )
    assert plain.sender is None and plain.entropy == (0.1, 0.2, 0.3, 0.4)
    tour = RE.parse_generation(
        _gen(sampler="tournament", nonce_P=None, nonce_O=None)
    )
    assert tour.true_record == 7
    sess = RE.parse_generation(_gen(session_id="d0", turn_idx=2))
    assert sess.unit == "d0"


@pytest.mark.parametrize(
    ("over", "match"),
    [
        ({"sender": None}, "sender"),
        ({"sampler": "plain"}, "sender"),
        ({"nonce_P": None}, "nonce_P"),
        ({"sampler": "tournament"}, "nonce"),
        ({"sender": "boss"}, "boss"),
        ({"model_revision": "main"}, "model_revision"),
        ({"entropy": [0.1]}, "entropy"),
        ({"trial": -1}, "trial"),
        ({"gen_token_ids": [1, -2]}, "token id"),
    ],
)
def test_parse_generation_invalid_raises(over, match) -> None:
    with pytest.raises(ValueError, match=match):
        RE.parse_generation(_gen(**over))


def test_parse_generation_missing_field_raises() -> None:
    raw = _gen()
    del raw["keyset"]
    with pytest.raises(ValueError, match="keyset"):
        RE.parse_generation(raw)


@pytest.mark.parametrize("k", [1, 3, 7])
def test_shard_trials_partition_contiguous(k: int) -> None:
    trials = [4, 2, 9, 2, 11, 0, 5]
    parts = [RE.shard_trials(trials, s, k) for s in range(k)]
    flat = [t for part in parts for t in part]
    assert flat == sorted(set(trials))
    assert all(len(p) in (len(flat) // k, -(-len(flat) // k)) for p in parts)
    with pytest.raises(ValueError, match="shard"):
        RE.shard_trials(trials, k, k)


# --- word edits and text conditions ------------------------------------------


def _toy_codec():
    """Character tokenizer whose decode merges no ids (identity round trip)."""
    alphabet = "abcdefghijklmnopqrstuvwxyz \n"

    def decode(ids):
        return "".join(alphabet[i] for i in ids)

    def encode(text):
        return [alphabet.index(c) for c in text]

    return alphabet, decode, encode


def test_edit_seed_stage_independent_and_distinct() -> None:
    s = RE.edit_seed("rs", "E09", "g0", 100, 0.05)
    assert s == RE.edit_seed("rs", "E09", "g0", 100, 0.05)
    assert RE.edit_seed("rs", "E09", "g0", 100, 0) == RE.edit_seed(
        "rs", "E09", "g0", 100, 0.0
    )
    others = {
        RE.edit_seed("rs", "E09", "g1", 100, 0.05),
        RE.edit_seed("rs", "E09", "g0", 200, 0.05),
        RE.edit_seed("rs", "E09", "g0", 100, 0.1),
        RE.edit_seed("rs2", "E09", "g0", 100, 0.05),
        RE.edit_seed("rs", "E23", "g0", 100, 0.05),
    }
    assert s not in others and len(others) == 5


def test_edit_text_deterministic_and_rate_zero_normalizes_space() -> None:
    text = "one two  three\nfour five six seven eight nine ten"
    a = RE.edit_text(text, 0.2, UNIGRAM, 11)
    b = RE.edit_text(text, 0.2, UNIGRAM, 11)
    assert a == b and len(a.deleted + a.substituted + a.inserted_after) == 2
    assert RE.edit_text(text, 0.0, UNIGRAM, 11).text == " ".join(text.split())


def test_text_conditions_prefixes_short_and_roundtrip() -> None:
    alphabet, decode, encode = _toy_codec()
    eos = len(alphabet)
    g = RE.parse_generation(
        _gen(gen_token_ids=[*encode("hello world again"), eos])
    )
    conds = RE.text_conditions(
        g, decode, encode, eos_ids=[eos], lengths=[5, 11, 20]
    )
    assert [(c.n, c.is_full, c.label) for c in conds] == [
        (5, False, "none"),
        (11, False, "none"),
    ]
    assert conds[0].text == "hello" and all(c.roundtrip for c in conds)
    whole = RE.text_conditions(g, decode, encode, eos_ids=[eos], lengths=[])
    assert [(c.n, c.is_full) for c in whole] == [(17, True)]


def test_text_conditions_roundtrip_false_when_retokenization_merges() -> None:
    alphabet, decode, base_encode = _toy_codec()

    def merge_encode(text):
        ids = base_encode(text.replace("ab", "z"))
        return ids

    g = RE.parse_generation(_gen(gen_token_ids=base_encode("xabyab")))
    conds = RE.text_conditions(
        g, decode, merge_encode, eos_ids=[], lengths=[2, 6]
    )
    assert [c.roundtrip for c in conds] == [True, False]


def test_text_conditions_edits_match_rederived_edit() -> None:
    _, decode, encode = _toy_codec()
    text = "the cat sat on the mat and then the dog ran far away"
    g = RE.parse_generation(_gen(gen_token_ids=encode(text)))
    unigram = unigram_from_counts({w: 1 for w in "xyz qrs uvw".split()})

    def edit(t, n, q):
        seed = RE.edit_seed("rs", "E09", g.gen_id, n, q)
        return RE.edit_text(t, q, unigram, seed)

    conds = RE.text_conditions(
        g,
        decode,
        encode,
        edit,
        eos_ids=[],
        lengths=[20, 40],
        edit_rates=[0.0, 0.5],
    )
    assert [(c.n, c.label) for c in conds] == [
        (20, "none"),
        (20, "word_q0.0"),
        (20, "word_q0.5"),
        (40, "none"),
        (40, "word_q0.0"),
        (40, "word_q0.5"),
    ]
    for c in conds:
        if c.edit_rate is None:
            assert c.base_text is None and c.n_edits is None
            continue
        assert c.base_text == decode(encode(text)[: c.n])
        seed = RE.edit_seed("rs", "E09", g.gen_id, c.n, c.edit_rate)
        again = RE.edit_text(c.base_text, c.edit_rate, unigram, seed)
        assert RE.text_sha256(again.text) == c.text_sha256
        assert c.observed == tuple(encode(c.text))
        assert c.n_words == len(c.base_text.split())
    assert conds[2].n_edits != (0, 0, 0) and conds[1].n_edits == (0, 0, 0)


def test_text_conditions_edit_rates_without_edit_raises() -> None:
    _, decode, encode = _toy_codec()
    g = RE.parse_generation(_gen(gen_token_ids=encode("abc")))
    with pytest.raises(ValueError, match="edit function"):
        RE.text_conditions(
            g, decode, encode, eos_ids=[], lengths=[2], edit_rates=[0.1]
        )


def test_prefix_reuse_only_when_retokenized_prefix_is_a_prefix() -> None:
    _, decode, base_encode = _toy_codec()

    def merge_encode(text):
        return base_encode(text.replace("ab", "z"))

    g_ok = RE.parse_generation(
        _gen(gen_id="ok", gen_token_ids=base_encode("cdcdcd"))
    )
    g_cut = RE.parse_generation(
        _gen(gen_id="cut", gen_token_ids=base_encode("xaxaby"))
    )
    conds = []
    for g in (g_ok, g_cut):
        conds += RE.text_conditions(
            g, decode, merge_encode, eos_ids=[], lengths=[4, 6]
        )
    seqs, refs = assign_sequences(
        [c.as_scaling() for c in conds], [1.0] * len(conds)
    )
    ok4, ok6, cut4, cut6 = refs
    assert ok4 == (ok6[0], 4) and ok6[1] == 6
    assert cut4[0] != cut6[0] and seqs[cut4[0]][1] == tuple(base_encode("xaxa"))
    assert [c.roundtrip for c in conds] == [True, True, True, False]
    assert len(seqs) == 3


# --- verifier inputs and end-to-end decisions --------------------------------


def _address(keyset: int, row: int, p: PPWParams = P16) -> int:
    keys = keyset_keyring(MASTER, keyset, Role.RECIPIENT)
    idx, _ = build_synthetic_index(keys, p, N_DB)
    return int(idx.addresses[row])


def _ppw_text(rng, n, role, row, nonce, p=P16, keyset=0, alpha=0.1):
    probs = [rng.dirichlet(np.full(V, alpha)) for _ in range(n)]
    keys = keyset_keyring(MASTER, keyset, role)
    idx, _ = build_synthetic_index(keys, p, N_DB)
    state = S.start_message(
        keys,
        p,
        int(idx.addresses[row]),
        np.random.default_rng(nonce),
        nu_P=nonce,
        nu_O=2,
    )
    for q in probs:
        S.sample_step(q, state)
    return state.tokens, probs


def _arrays(texts, k=8):
    """Score arrays whose scorer is each text's generating distribution."""
    ids, p_obs, top_ids, top_p, offsets = [], [], [], [], [0]
    for toks, probs in texts:
        for t, q in zip(toks, probs, strict=True):
            idx = np.sort(np.argsort(-q, kind="stable")[:k])
            ids.append(t)
            p_obs.append(q[t])
            top_ids.append(idx)
            top_p.append(q[idx])
        offsets.append(offsets[-1] + len(toks))
    return {
        "ids.npy": np.array(ids, np.int32),
        "p_obs.npy": np.array(p_obs),
        "top_ids.npy": np.array(top_ids, np.int32),
        "top_p.npy": np.array(top_p, np.float32),
        "seq_offsets.npy": np.array(offsets, np.int64),
    }


@pytest.fixture(scope="module")
def recipient():
    keys = keyset_keyring(MASTER, 0, Role.RECIPIENT)
    idx, _ = build_synthetic_index(keys, P16, N_DB)
    org = org_verifier(OrgMode.SHARED, keyset_org_root(MASTER, 0, "R"), [0])
    return keys, decode_index(idx, P16), org, idx.addresses


@pytest.fixture(scope="module")
def texts():
    rng = np.random.default_rng(0)
    return [
        _ppw_text(rng, 160, Role.RECIPIENT, 37, 5),
        _ppw_text(rng, 160, Role.COLLEAGUE, 37, 5),
    ]


def test_verifier_inputs_slices_and_kinds(texts) -> None:
    a = _arrays(texts)
    ids, si = RE.verifier_inputs(a, 1, 50, "text")
    assert ids == list(texts[1][0][:50]) and si is None
    _, lr = RE.verifier_inputs(a, 0, 30, "lr")
    np.testing.assert_allclose(
        lr.p_obs, [q[t] for t, q in zip(*texts[0], strict=False)][:30]
    )
    assert lr.top_ids is None
    _, du = RE.verifier_inputs(a, 0, 30, "dual")
    assert du.top_ids.shape == (30, 8)
    with pytest.raises(ValueError, match="overruns"):
        RE.verifier_inputs(a, 0, 161, "text")
    with pytest.raises(ValueError, match="outside"):
        RE.verifier_inputs(a, 2, 1, "text")
    no_top = {**a, "top_ids.npy": np.zeros((320, 0), np.int32)}
    with pytest.raises(ValueError, match="top-k"):
        RE.verifier_inputs(no_top, 0, 10, "match")


@pytest.mark.parametrize("statistic", ["lr", "dual", "text"])
def test_owner_text_authenticates_exact_record(
    statistic, texts, recipient
) -> None:
    keys, dix, org, _ = recipient
    toks, si = RE.verifier_inputs(_arrays(texts), 0, 160, statistic)
    res = verify_artifact(
        [toks],
        keys,
        P16,
        statistic,
        scoring=None if si is None else [si],
        index=dix,
        org=org,
    )
    f = RE.ppw_fields(res, "recipient", 37, P16.K)
    assert f["priv_status"] == Status.AUTHENTICATED.value
    assert f["priv_record"] == 37 and f["priv_correct"]
    assert not f["misattribution"] and f["ai_detect"] and f["org_detect"]
    assert f["log_B_FA"] <= math.log(P16.alpha_FA)


def test_colleague_text_not_attributed(texts, recipient) -> None:
    keys, dix, org, _ = recipient
    toks, si = RE.verifier_inputs(_arrays(texts), 1, 160, "lr")
    res = verify_artifact(
        [toks], keys, P16, "lr", scoring=[si], index=dix, org=org
    )
    f = RE.ppw_fields(res, "colleague", 37, P16.K)
    assert f["priv_status"] != Status.AUTHENTICATED.value
    assert f["ai_detect"] and f["org_detect"]
    assert not f["priv_correct"] and not f["misattribution"]


def test_ppw_fields_cross_key_authentication_is_misattribution(
    texts, recipient
) -> None:
    keys, dix, org, _ = recipient
    toks, si = RE.verifier_inputs(_arrays(texts), 0, 160, "lr")
    res = verify_artifact(
        [toks], keys, P16, "lr", scoring=[si], index=dix, org=org
    )
    f = RE.ppw_fields(res, "colleague", 37, P16.K)
    assert f["priv_auth"] and not f["priv_correct"] and f["misattribution"]


def test_match_win_true_distribution_wins_every_general_slot(
    texts, recipient
) -> None:
    keys = recipient[0]
    toks, si = RE.verifier_inputs(_arrays(texts, k=64), 0, 160, "match")
    ev = extract_evidence(toks, keys, P16, si)
    mw = RE.match_win(ev, keys, P16)
    assert mw["slots"] == int((ev.layer == "A").sum()) > 10
    assert mw["wins"] == mw["slots"]
    assert 0 < mw["null_sum"] < mw["slots"]


def test_match_win_plain_text_near_null(recipient) -> None:
    keys = recipient[0]
    rng = np.random.default_rng(4)
    probs = [rng.dirichlet(np.full(V, 0.1)) for _ in range(400)]
    toks = [int(rng.choice(V, p=q)) for q in probs]
    _, si = RE.verifier_inputs(_arrays([(toks, probs)]), 0, 400, "match")
    ev = extract_evidence(toks, keys, P16, si)
    mw = RE.match_win(ev, keys, P16)
    assert abs(mw["wins"] - mw["null_sum"]) < 4 * math.sqrt(mw["slots"])
    with pytest.raises(ValueError, match="top-k"):
        RE.match_win(extract_evidence(toks, keys, P16), keys, P16)


def test_tournament_fields_owner_and_plain(recipient) -> None:
    keys, _, _, addresses = recipient
    cfg = T.TournamentConfig()
    rng = np.random.default_rng(2)
    state = T.TournamentState(
        keyset_keyring(MASTER, 0, Role.RECIPIENT),
        P16,
        cfg,
        int(addresses[11]),
        np.random.default_rng(3),
    )
    plain = []
    for _ in range(120):
        q = rng.dirichlet(np.ones(V))
        T.sample_step(q, state)
        plain.append(int(rng.choice(V, p=q)))
    f = RE.tournament_fields(
        state.tokens, keys, P16, cfg, addresses, "recipient", 11
    )
    assert f["priv_status"] == "authenticated" and f["priv_correct"]
    assert f["ai_detect"] and f["org_detect"] and not f["misattribution"]
    assert f["scored"]["P"] == f["scored"]["A"] > 100
    g = RE.tournament_fields(plain, keys, P16, cfg, addresses, None, None)
    assert not g["ai_detect"] and not g["org_detect"] and not g["priv_auth"]


# --- E25 relationship resolution ---------------------------------------------


def test_record_metadata_and_relationships() -> None:
    assert RE.record_project_harness(0) == (0, 0)
    assert RE.record_project_harness(1234) == (3, 4)
    assert RE.row_relationship(100) is Relationship.SAME_HARNESS
    assert RE.row_relationship(3) is Relationship.SAME_PROJECT
    assert RE.row_relationship(10) is Relationship.SAME_ORG
    with pytest.raises(ValueError, match="recipient"):
        RE.row_relationship(0)


@pytest.mark.parametrize(
    "cls", ["same_harness", "same_project", "same_org", "external"]
)
def test_sample_record_row_matches_class(cls: str) -> None:
    rng = np.random.default_rng(0)
    rows = [RE.sample_record_row(cls, 1000, rng) for _ in range(50)]
    assert all(0 < r < 1000 or cls in ("same_org", "external") for r in rows)
    if cls in ("same_harness", "same_project"):
        want = RE.TRUE_RELATIONSHIP[RE.SenderClass(cls)]
        assert {RE.row_relationship(r) for r in rows} == {want}
    with pytest.raises(ValueError, match="no record"):
        RE.sample_record_row("unwatermarked", 10, rng)


def _fields(auth_row=None, status="abstain", org=False, ai=False) -> dict:
    return {
        "priv_auth": auth_row is not None,
        "priv_record": auth_row,
        "priv_status": "authenticated" if auth_row is not None else status,
        "org_detect": org,
        "ai_detect": ai,
    }


@pytest.mark.parametrize(
    ("fields", "cls", "resolved", "correct", "higher"),
    [
        (
            _fields(200, org=True, ai=True),
            "same_harness",
            "same_harness",
            True,
            False,
        ),
        (
            _fields(5, org=True, ai=True),
            "same_project",
            "same_project",
            True,
            False,
        ),
        (
            _fields(5, org=True, ai=True),
            "same_org",
            "same_project",
            False,
            True,
        ),
        (_fields(org=True, ai=True), "same_project", "same_org", False, False),
        (_fields(ai=True), "same_org", "external_agent", False, False),
        (_fields(ai=True), "external", "external_agent", True, False),
        (_fields(org=True, ai=True), "external", "same_org", False, True),
        (_fields(status="likely"), "unwatermarked", "unknown", True, False),
    ],
)
def test_resolve_decision_rule(fields, cls, resolved, correct, higher) -> None:
    addresses = np.arange(1000, dtype=np.uint64) * 3 + 1
    res = RE.resolve_decision(fields, addresses)
    out = RE.resolution_fields(res, cls)
    assert out["resolved"] == resolved
    assert out["resolution_correct"] is correct
    assert out["higher_than_true"] is higher
    if fields["priv_auth"]:
        assert res.record.address == int(addresses[fields["priv_record"]])


# --- regeneration, entropy ---------------------------------------------------


@pytest.mark.parametrize(
    ("a", "b", "cpl", "first", "after"),
    [
        ([1, 2, 3, 4], [1, 2, 3, 9], 3, True, True),
        ([1, 2, 3], [1, 2, 4], 2, True, False),
        ([1, 2], [1, 2], 2, True, None),
        ([5, 2, 3], [1, 2, 3], 0, False, None),
        ([], [1], 0, None, None),
    ],
)
def test_pair_fields_hand_cases(a, b, cpl, first, after) -> None:
    f = RE.pair_fields(a, b, 2)
    assert f == {
        "first_agree": first,
        "common_prefix": cpl,
        "agree_after_h": after,
    }


def test_linkability_auc_hand_example_and_ci() -> None:
    pos = {"a": 3.0, "b": 5.0, "x": 9.0}
    neg = {"a": 1.0, "b": 5.0, "y": 0.0}
    est = RE.linkability_auc(pos, neg, n_boot=200, seed=1)
    assert est.value == pytest.approx(0.625)
    assert est.lo <= est.value <= est.hi
    tied = RE.linkability_auc({"a": 1, "b": 1}, {"a": 1, "b": 1}, n_boot=50)
    assert (tied.value, tied.lo, tied.hi) == (0.5, 0.5, 0.5)
    with pytest.raises(ValueError, match="2 prompts"):
        RE.linkability_auc({"a": 1.0}, {"a": 2.0})


def test_entropy_fields_hand_values() -> None:
    f = RE.entropy_fields([1.0, 2.0, 3.0, 6.0], openings=2)
    assert f == {
        "entropy_steps": 4,
        "entropy_mean": 3.0,
        "entropy_open_steps": 2,
        "entropy_open_mean": 1.5,
    }
    assert RE.entropy_fields([], 5)["entropy_mean"] is None
