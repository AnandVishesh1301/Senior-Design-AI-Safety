from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest
from scipy.special import xlogy

from senior_design_ai_safety.ppw import keys as K
from senior_design_ai_safety.ppw import replay as R
from senior_design_ai_safety.ppw.codeword import chunks, codeword
from senior_design_ai_safety.ppw.params import PPWParams
from senior_design_ai_safety.ppw.prf import slot_uniforms
from senior_design_ai_safety.ppw.sampler import race_argmax
from senior_design_ai_safety.ppw.slots import chunk_of, eta_chunk, plan_slots
from senior_design_ai_safety.ppw.stats import (
    log_gamma_sf_int,
    match_candidates,
    match_indicator,
    text_scores,
)

MASTER = bytes(range(32))
P = PPWParams()
OWNER_KEYS = K.keyset_keyring(MASTER, 0, K.Role.RECIPIENT)
COLL_KEYS = K.keyset_keyring(MASTER, 0, K.Role.COLLEAGUE)
EXT_KEYS = K.keyset_keyring(MASTER, 0, K.Role.EXTERNAL)
ADDR, ADDR_C, ADDR_X = 0x9A3F21C7, 0x01234567, 0x7654321F
OWNER = R.Writer("owner", OWNER_KEYS, ADDR)
COLLEAGUE = R.Writer("colleague", COLL_KEYS, ADDR_C)
EXTERNAL = R.Writer("external", EXT_KEYS, ADDR_X)
HUMAN = R.Writer("human")
PAYLOAD = 0xABCDEF12345678


def _zipf_bank(
    n_rows: int = 120, k: int = 32, V: int = 300, seed: int = 0
) -> R.ReplayBank:
    rng = np.random.default_rng(seed)
    probs, tail = np.zeros((n_rows, k)), np.zeros(n_rows)
    ent, sp2 = np.zeros(n_rows), np.zeros(n_rows)
    for i in range(n_rows):
        p = np.arange(1, V + 1.0) ** -rng.uniform(1.3, 2.3)
        p /= p.sum()
        probs[i], tail[i] = p[:k], 1.0 - p[:k].sum()
        ent[i], sp2[i] = -(p * np.log(p)).sum(), (p * p).sum()
    return R.ReplayBank(
        probs=probs,
        tail=tail,
        entropy=ent,
        sum_p2=sp2,
        content_class=np.array(["C1", "C2", "C3"])[np.arange(n_rows) % 3],
        prompt_index=np.arange(n_rows) // 10,
        step=np.arange(n_rows) % 10,
    )


def _bank_from(top: np.ndarray, tail: np.ndarray, **kw) -> R.ReplayBank:
    spread = 1000
    t64 = np.asarray(top, dtype=np.float64)
    fields = dict(
        probs=top,
        tail=tail,
        entropy=-xlogy(t64, t64).sum(1) - xlogy(tail, tail / spread),
        sum_p2=(t64 * t64).sum(1) + tail * tail / spread,
        content_class=np.full(top.shape[0], "C1"),
        prompt_index=np.zeros(top.shape[0], dtype=np.int64),
        step=np.arange(top.shape[0]),
    )
    fields.update(kw)
    return R.ReplayBank(**fields)


BANK = _zipf_bank()


def _race_key_eta(
    keys: K.KeyRing,
    params: PPWParams,
    layer: str,
    ctx: tuple[int, ...],
    seg: R.Segment,
    payload: int | None = None,
) -> tuple[bytes, int]:
    if layer == "A":
        return keys.K_A, 0
    if layer == "O":
        if keys.org_mode is K.OrgMode.TOKEN:
            j = chunk_of(keys.K_O, ctx, params.org_token_chunks)
            w = params.org_token_width
            return keys.K_O, eta_chunk(j, (payload >> (w * j)) & (2**w - 1))
        return keys.K_O, seg.nu_O
    c = chunks(codeword(keys, seg.address, seg.nu_P), params.K, params.width)
    j = chunk_of(keys.K_P_chunk, ctx, params.K)
    return keys.K_P_race, eta_chunk(j, int(c[j]))


def _assert_segment_races(
    text: R.ReplayText,
    seg_index: int,
    keys: K.KeyRing,
    params: PPWParams = P,
    payload: int | None = None,
) -> R.SlotPlan:
    where = np.flatnonzero(text.source == seg_index)
    lo, hi = int(where[0]), int(where[-1]) + 1
    seg = text.segments[seg_index]
    plan = plan_slots(text.tokens[lo:hi], keys, params)
    embedded = set(np.flatnonzero(text.layer[lo:hi] != "").tolist())
    assert embedded == set(plan.pos.tolist())
    for t, layer, ctx in zip(plan.pos, plan.layer, plan.ctx, strict=True):
        assert text.layer[lo + t] == layer
        ids, p = text.block(lo + t)
        c = tuple(ctx.tolist())
        key, eta = _race_key_eta(keys, params, str(layer), c, seg, payload)
        u = slot_uniforms(key, str(layer), c, eta, ids, params.prf)
        assert race_argmax(p, u, ids) == text.obs[lo + t]
    return plan


def _general_log_p(text: R.ReplayText, keys: K.KeyRing) -> float:
    plan = plan_slots(text.tokens, keys, P)
    a = plan.layer == "A"
    u = np.array(
        [
            slot_uniforms(keys.K_A, "A", tuple(c.tolist()), 0, [int(x)])[0]
            for c, x in zip(plan.ctx[a], text.tokens[plan.pos[a]], strict=True)
        ]
    )
    return log_gamma_sf_int(float(text_scores(u).sum()), int(a.sum()))


# --- bank -------------------------------------------------------------------


def test_bank_zipf_rows_entropy_near_two_nats_and_read_only() -> None:
    assert BANK.n_rows == 120
    assert 1.5 < BANK.entropy.mean() < 2.5
    for name in ("probs", "tail", "entropy", "count", "content_class"):
        assert not getattr(BANK, name).flags.writeable
    assert (BANK.count == 32).all()


def test_bank_row_probs_tail_last_sums_to_one() -> None:
    p = BANK.row_probs(7)
    assert p.shape == (33,)
    assert math.isclose(p.sum(), 1.0, abs_tol=1e-15)
    total = BANK.probs[7].sum() + BANK.tail[7]
    np.testing.assert_allclose(p[:-1], BANK.probs[7] / total, rtol=1e-15)
    assert math.isclose(p[-1], BANK.tail[7] / total, rel_tol=1e-15)
    with pytest.raises(ValueError, match="outside"):
        BANK.row_probs(BANK.n_rows)


def test_bank_float32_probs_within_roundoff_accepted_offset_raises() -> None:
    rng = np.random.default_rng(3)
    top64 = rng.dirichlet(np.ones(20), size=5) * 0.9
    tail = 1.0 - top64.sum(1)
    bank32 = _bank_from(top64.astype(np.float32), tail)
    assert bank32.probs.dtype == np.float32
    assert math.isclose(bank32.row_probs(0).sum(), 1.0, abs_tol=1e-15)
    with pytest.raises(ValueError, match="sum to 1"):
        _bank_from(top64.astype(np.float32), tail + 1e-6)


def test_bank_float64_sum_off_by_1e8_raises() -> None:
    top = np.array([[0.5, 0.3]])
    with pytest.raises(ValueError, match="row 0: top \\+ tail"):
        _bank_from(top, np.array([0.2 + 1e-8]))


@pytest.mark.parametrize(
    ("change", "match"),
    [
        ({"probs": np.array([[0.6, -0.1, 0.3]])}, "outside"),
        ({"count": np.array([2])}, "beyond count"),
        ({"entropy": np.array([0.5])}, "entropy below"),
        ({"sum_p2": np.array([0.9])}, "sum_p2"),
        ({"sum_p2": np.array([0.1])}, "sum_p2"),
        ({"content_class": np.array([""])}, "content_class"),
        ({"tail": np.array([-0.1])}, "tail"),
        ({"step": np.array([1.5])}, "step"),
    ],
)
def test_bank_invalid_rows_raise(change: dict, match: str) -> None:
    top = np.array([[0.5, 0.3, 0.1]])
    with pytest.raises(ValueError, match=match):
        _bank_from(top, **{"tail": np.array([0.1]), **change})


def test_bank_ragged_count_uses_first_entries() -> None:
    top = np.array([[0.7, 0.2, 0.0], [0.5, 0.25, 0.15]])
    bank = _bank_from(top, np.array([0.1, 0.1]), count=np.array([2, 3]))
    np.testing.assert_allclose(bank.row_probs(0), [0.7, 0.2, 0.1])
    np.testing.assert_allclose(bank.row_probs(1), [0.5, 0.25, 0.15, 0.1])


def test_bank_select_classes_keeps_only_those_rows() -> None:
    sub = BANK.select_classes(["C1", "C3"])
    assert sub.n_rows == 80
    assert set(sub.content_class.tolist()) == {"C1", "C3"}
    np.testing.assert_array_equal(sub.probs[0], BANK.probs[0])
    np.testing.assert_array_equal(sub.probs[1], BANK.probs[2])
    with pytest.raises(ValueError, match="missing"):
        BANK.select_classes(["C1", "C9"])
    with pytest.raises(ValueError, match="empty"):
        BANK.select_classes([])


# --- relabeling ---------------------------------------------------------------


def test_relabel_ids_distinct_in_range_fresh_per_call() -> None:
    rng = np.random.default_rng(0)
    a, b = R.relabel_ids(rng, 4097), R.relabel_ids(rng, 4097)
    for ids in (a, b):
        assert ids.dtype == np.int64 and ids.shape == (4097,)
        assert np.unique(ids).size == 4097
        assert ids.min() >= 0 and ids.max() < 2**31
    assert np.intersect1d(a, b).size < 5
    with pytest.raises(ValueError):
        R.relabel_ids(rng, 0)


# --- replay messages ----------------------------------------------------------


def test_replay_owner_smoke_layer_counts_quarter_quarter_half() -> None:
    n = 400
    text = R.replay_message(BANK, n, OWNER, P, np.random.default_rng(1))
    assert text.n == n and text.tokens.dtype == np.int64
    assert (text.layer[: P.h] == "").all()
    plan = plan_slots(text.tokens, OWNER_KEYS, P)
    assert plan.pos.size == n - P.h
    np.testing.assert_array_equal(np.flatnonzero(text.layer != ""), plan.pos)
    np.testing.assert_array_equal(text.layer[plan.pos], plan.layer)
    m = n - P.h
    for layer, share in zip("AOP", (0.25, 0.25, 0.5), strict=True):
        count = int((plan.layer == layer).sum())
        sd = math.sqrt(m * share * (1 - share))
        assert abs(count - m * share) < 4 * sd, (layer, count)


def test_replay_owner_races_reproduce_with_owner_keys() -> None:
    text = R.replay_message(BANK, 150, OWNER, P, np.random.default_rng(2))
    seg = text.segments[0]
    assert (seg.label, seg.n, seg.address) == ("owner", 150, ADDR)
    assert 0 <= seg.nu_P < 2**P.k_P and 0 <= seg.nu_O < 2**P.k_O
    plan = _assert_segment_races(text, 0, OWNER_KEYS)
    assert set(plan.layer.tolist()) == {"A", "O", "P"}


def test_replay_general_layer_evidence_owner_strong_human_null() -> None:
    owner = R.replay_message(BANK, 400, OWNER, P, np.random.default_rng(4))
    human = R.replay_message(BANK, 400, HUMAN, P, np.random.default_rng(4))
    assert _general_log_p(owner, OWNER_KEYS) < -20.0
    assert _general_log_p(human, OWNER_KEYS) > math.log(1e-3)


def test_replay_blocks_distinct_ids_from_bank_rows_and_p_hat() -> None:
    text = R.replay_message(BANK, 60, OWNER, P, np.random.default_rng(5))
    rows = np.stack([BANK.row_probs(r) for r in range(BANK.n_rows)])
    for t in range(text.n):
        ids, p = text.block(t)
        assert np.unique(ids).size == ids.size == 33
        assert (rows == p).all(axis=1).any()
        assert text.p_hat[t] == p[text.obs[t]]
        assert text.tokens[t] == ids[text.obs[t]]
    assert (text.edit == R.EditKind.ORIGINAL).all()
    assert (text.labels == "owner").all()


def test_replay_plain_writer_no_layers_no_nonces() -> None:
    text = R.replay_message(BANK, 50, HUMAN, P, np.random.default_rng(6))
    assert (text.layer == "").all()
    assert text.segments == (R.Segment("human", 50),)


def test_replay_same_seed_identical_other_seed_differs() -> None:
    a = R.replay_message(BANK, 80, OWNER, P, np.random.default_rng(7))
    b = R.replay_message(BANK, 80, OWNER, P, np.random.default_rng(7))
    c = R.replay_message(BANK, 80, OWNER, P, np.random.default_rng(8))
    for name in ("ptr", "ids", "probs", "obs", "layer"):
        np.testing.assert_array_equal(getattr(a, name), getattr(b, name))
    assert a.segments == b.segments
    assert not np.array_equal(a.tokens, c.tokens)


def test_replay_paired_configs_share_rows_and_relabelings() -> None:
    p412 = dataclasses.replace(P, K=4, width=12)
    a = R.replay_message(BANK, 200, OWNER, P, np.random.default_rng(9))
    b = R.replay_message(BANK, 200, OWNER, p412, np.random.default_rng(9))
    for name in ("ptr", "ids", "probs"):
        np.testing.assert_array_equal(getattr(a, name), getattr(b, name))
    assert a.segments == b.segments
    assert not np.array_equal(a.tokens, b.tokens)


def test_replay_h1_skips_only_first_token() -> None:
    p1 = dataclasses.replace(P, h=1)
    text = R.replay_message(BANK, 60, OWNER, p1, np.random.default_rng(10))
    assert text.layer[0] == "" and (text.layer[1:] != "").all()
    _assert_segment_races(text, 0, OWNER_KEYS, p1)


def test_replay_repeated_context_plain_and_matches_verifier(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        R, "relabel_ids", lambda rng, k: np.arange(k, dtype=np.int64)
    )
    text = R.replay_message(BANK, 300, OWNER, P, np.random.default_rng(11))
    toks = text.tokens.tolist()
    ctxs = [tuple(toks[t - 2 : t]) for t in range(2, len(toks))]
    first = {c: 2 + i for i, c in reversed(list(enumerate(ctxs)))}
    assert len(first) < len(ctxs)
    assert set(np.flatnonzero(text.layer != "").tolist()) == set(first.values())
    _assert_segment_races(text, 0, OWNER_KEYS)


def test_replay_tail_token_frequency_matches_tail_mass() -> None:
    rng = np.random.default_rng(12)
    top = rng.dirichlet(np.ones(10), size=40) * 0.6
    heavy = _bank_from(top, 1.0 - top.sum(1))
    text = R.replay_message(heavy, 4000, HUMAN, P, np.random.default_rng(13))
    is_tail = text.obs == np.diff(text.ptr) - 1
    sd = math.sqrt(4000 * 0.4 * 0.6)
    assert abs(int(is_tail.sum()) - 1600) < 4 * sd
    np.testing.assert_allclose(text.p_hat[is_tail], 0.4, rtol=1e-12)
    zero = _bank_from(top / 0.6, np.zeros(40))
    text0 = R.replay_message(zero, 2000, OWNER, P, np.random.default_rng(14))
    assert (text0.obs < np.diff(text0.ptr) - 1).all()


def test_replay_tail_token_wins_races_with_tail_p_hat() -> None:
    rng = np.random.default_rng(15)
    top = rng.dirichlet(np.ones(10), size=40) * 0.6
    heavy = _bank_from(top, 1.0 - top.sum(1))
    text = R.replay_message(heavy, 300, OWNER, P, np.random.default_rng(16))
    won = (text.obs == np.diff(text.ptr) - 1) & (text.layer != "")
    assert won.sum() > 50
    np.testing.assert_allclose(text.p_hat[won], 0.4, rtol=1e-12)
    _assert_segment_races(text, 0, OWNER_KEYS)


def test_replay_invalid_arguments_raise() -> None:
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError, match="message-scoped"):
        R.replay_message(
            BANK, 10, OWNER, dataclasses.replace(P, nonce_scope="session"), rng
        )
    with pytest.raises(ValueError, match="no nonces"):
        R.replay_message(BANK, 10, HUMAN, P, rng, nu_P=1)
    with pytest.raises(ValueError, match=">= 1"):
        R.replay_message(BANK, 0, OWNER, P, rng)
    with pytest.raises(ValueError, match="plain writers"):
        R.Writer("human", address=5)
    with pytest.raises(ValueError, match="reserved"):
        R.Writer(R.EDIT_LABEL)


def test_replay_token_mode_needs_payload_and_carries_it() -> None:
    keys = K.keyset_keyring(MASTER, 0, K.Role.RECIPIENT, K.OrgMode.TOKEN)
    rng = np.random.default_rng(17)
    with pytest.raises(ValueError, match="org_payload"):
        R.replay_message(BANK, 10, R.Writer("owner", keys, ADDR), P, rng)
    writer = R.Writer("owner", keys, ADDR, org_payload=PAYLOAD)
    text = R.replay_message(BANK, 120, writer, P, rng)
    plan = _assert_segment_races(text, 0, keys, payload=PAYLOAD)
    assert (plan.layer == "O").any()


# --- splices ------------------------------------------------------------------


@pytest.mark.parametrize(
    "parts",
    [
        ((OWNER, 100), (EXTERNAL, 100)),
        ((EXTERNAL, 100), (OWNER, 100)),
        ((OWNER, 100), (COLLEAGUE, 100)),
        ((OWNER, 150), (R.Writer("foreign"), 20)),
        ((R.Writer("foreign"), 200),),
    ],
)
def test_splice_labels_align_with_segments(parts: tuple) -> None:
    text = R.splice(BANK, parts, P, np.random.default_rng(18))
    lengths = [n for _, n in parts]
    assert text.n == sum(lengths)
    np.testing.assert_array_equal(
        text.source, np.repeat(np.arange(len(parts)), lengths)
    )
    np.testing.assert_array_equal(
        text.labels, np.repeat([w.label for w, _ in parts], lengths)
    )
    starts = np.cumsum([0, *lengths[:-1]])
    for i, ((writer, n), s) in enumerate(zip(parts, starts, strict=True)):
        assert (text.segments[i].label, text.segments[i].n) == (writer.label, n)
        assert (text.layer[s : s + P.h] == "").all()
        if writer.watermarked:
            _assert_segment_races(text, i, writer.keys)
        else:
            assert (text.layer[s : s + n] == "").all()


def test_splice_same_writer_shares_nonces_and_codeword() -> None:
    parts = ((OWNER, 75), (HUMAN, 60), (OWNER, 75))
    text = R.splice(BANK, parts, P, np.random.default_rng(19))
    s0, s1, s2 = text.segments
    assert (s0.nu_P, s0.nu_O) == (s2.nu_P, s2.nu_O)
    assert s1.nu_P is None and s1.address is None
    for i in (0, 2):
        _assert_segment_races(text, i, OWNER_KEYS)
    assert (text.layer[75:135] == "").all()
    assert (text.layer[[0, 1, 135, 136]] == "").all()


def test_splice_roles_share_general_key_and_org_as_specified() -> None:
    assert OWNER_KEYS.K_A == COLL_KEYS.K_A == EXT_KEYS.K_A
    assert OWNER_KEYS.K_O == COLL_KEYS.K_O != EXT_KEYS.K_O
    assert (
        len({OWNER_KEYS.K_P_race, COLL_KEYS.K_P_race, EXT_KEYS.K_P_race}) == 3
    )


def test_concat_texts_shifts_blocks_and_sources() -> None:
    a = R.replay_message(BANK, 5, OWNER, P, np.random.default_rng(20))
    b = R.edit_tokens(
        R.replay_message(BANK, 6, HUMAN, P, np.random.default_rng(21)),
        0.5,
        BANK,
        np.random.default_rng(22),
    )
    c = R.concat_texts([a, b])
    assert c.n == a.n + b.n
    np.testing.assert_array_equal(
        c.tokens, np.concatenate([a.tokens, b.tokens])
    )
    np.testing.assert_array_equal(c.p_hat, np.concatenate([a.p_hat, b.p_hat]))
    np.testing.assert_array_equal(
        c.source, np.concatenate([a.source, np.where(b.source < 0, -1, 1)])
    )
    assert c.segments == a.segments + b.segments
    with pytest.raises(ValueError):
        R.concat_texts([])


# --- token edits --------------------------------------------------------------


def _kind_counts(before: R.ReplayText, after: R.ReplayText) -> tuple[int, ...]:
    n_sub = int((after.edit == R.EditKind.SUBSTITUTED).sum())
    n_ins = int((after.edit == R.EditKind.INSERTED).sum())
    return n_sub, n_ins, before.n - after.n + n_ins


def test_edit_tokens_counts_types_and_order() -> None:
    base = R.replay_message(BANK, 150, OWNER, P, np.random.default_rng(23))
    out = R.edit_tokens(base, 0.2, BANK, np.random.default_rng(24))
    n_sub, n_ins, n_del = _kind_counts(base, out)
    assert n_sub + n_ins + n_del == 30
    assert min(n_sub, n_ins, n_del) > 0
    kept = out.edit == R.EditKind.ORIGINAL
    assert kept.sum() == 150 - n_sub - n_del
    first_ids = base.ids[base.ptr[:-1]].tolist()
    pos = [first_ids.index(i) for i in out.ids[out.ptr[:-1][kept]]]
    assert pos == sorted(pos)
    np.testing.assert_array_equal(out.tokens[kept], base.tokens[pos])
    np.testing.assert_array_equal(out.layer[kept], base.layer[pos])
    np.testing.assert_array_equal(out.source[kept], base.source[pos])
    assert (out.source[~kept] == -1).all() and (out.layer[~kept] == "").all()
    assert (out.labels[~kept] == R.EDIT_LABEL).all()


def test_edit_tokens_substitute_keeps_block_changes_token() -> None:
    base = R.replay_message(BANK, 150, OWNER, P, np.random.default_rng(25))
    out = R.edit_tokens(base, 0.3, BANK, np.random.default_rng(26))
    first_ids = base.ids[base.ptr[:-1]].tolist()
    subs = np.flatnonzero(out.edit == R.EditKind.SUBSTITUTED)
    assert subs.size > 5
    for t in subs:
        s = first_ids.index(int(out.ids[out.ptr[t]]))
        np.testing.assert_array_equal(out.block(t)[0], base.block(s)[0])
        np.testing.assert_array_equal(out.block(t)[1], base.block(s)[1])
        assert out.tokens[t] != base.tokens[s]
        assert out.p_hat[t] == base.block(s)[1][out.obs[t]]


def test_edit_tokens_inserted_blocks_fresh_bank_rows() -> None:
    base = R.replay_message(BANK, 150, HUMAN, P, np.random.default_rng(27))
    out = R.edit_tokens(base, 0.3, BANK, np.random.default_rng(28))
    rows = np.stack([BANK.row_probs(r) for r in range(BANK.n_rows)])
    ins = np.flatnonzero(out.edit == R.EditKind.INSERTED)
    assert ins.size > 5
    base_ids = set(base.ids.tolist())
    for t in ins:
        ids, p = out.block(t)
        assert not base_ids.intersection(ids.tolist())
        assert (rows == p).all(axis=1).any()
        assert out.p_hat[t] == p[out.obs[t]]


def test_edit_tokens_q0_identity_and_deterministic() -> None:
    base = R.replay_message(BANK, 40, OWNER, P, np.random.default_rng(29))
    same = R.edit_tokens(base, 0.0, BANK, np.random.default_rng(30))
    for name in ("ptr", "ids", "probs", "obs", "source", "layer", "edit"):
        np.testing.assert_array_equal(getattr(same, name), getattr(base, name))
    a = R.edit_tokens(base, 0.25, BANK, np.random.default_rng(31))
    b = R.edit_tokens(base, 0.25, BANK, np.random.default_rng(31))
    np.testing.assert_array_equal(a.ids, b.ids)
    np.testing.assert_array_equal(a.obs, b.obs)


def test_edit_tokens_count_rounds_half_up() -> None:
    base = R.replay_message(BANK, 50, HUMAN, P, np.random.default_rng(32))
    out = R.edit_tokens(base, 0.05, BANK, np.random.default_rng(33))
    assert sum(_kind_counts(base, out)) == 3


def test_edit_tokens_kinds_uniform_over_three() -> None:
    base = R.replay_message(BANK, 3000, HUMAN, P, np.random.default_rng(34))
    out = R.edit_tokens(base, 1.0, BANK, np.random.default_rng(35))
    counts = _kind_counts(base, out)
    assert sum(counts) == 3000
    sd = math.sqrt(3000 / 3 * 2 / 3)
    for c in counts:
        assert abs(c - 1000) < 4 * sd, counts


def test_resample_excluding_conditional_law_and_tail_fallback() -> None:
    rng = np.random.default_rng(36)
    p = np.array([0.5, 0.3, 0.2, 0.0])
    draws = np.array([R._resample_excluding(p, 0, rng) for _ in range(20000)])
    assert set(np.unique(draws).tolist()) == {1, 2}
    freq = (draws == 1).mean()
    assert abs(freq - 0.6) < 4 * math.sqrt(0.24 / 20000)
    assert R._resample_excluding(np.array([1.0, 0.0, 0.0]), 0, rng) == 2
    with pytest.raises(ValueError, match="tail"):
        R._resample_excluding(np.array([0.0, 1.0]), 1, rng)


# --- verifier inputs ----------------------------------------------------------


def test_verifier_inputs_aligned_with_edited_text() -> None:
    base = R.replay_message(BANK, 120, OWNER, P, np.random.default_rng(37))
    text = R.edit_tokens(base, 0.1, BANK, np.random.default_rng(38))
    vi = R.verifier_inputs(text, k=8)
    np.testing.assert_array_equal(vi.tokens, text.tokens)
    np.testing.assert_array_equal(vi.p_hat, text.p_hat)
    assert vi.top_ids.shape == (text.n, 8) and (vi.top_count == 8).all()
    for t in range(text.n):
        ids, p = vi.top(t)
        assert (np.diff(ids) > 0).all()
        _, bp = text.block(t)
        assert p.min() >= np.sort(bp)[-8]
        cs = match_candidates(ids, p, int(vi.tokens[t]), float(vi.p_hat[t]))
        assert math.isclose(cs.pi, cs.q[cs.obs])


def test_verifier_inputs_short_blocks_padded_and_ties_to_lowest_id() -> None:
    text = R.ReplayText(
        ptr=np.array([0, 4, 6]),
        ids=np.array([50, 10, 30, 20, 7, 3]),
        probs=np.array([0.25, 0.25, 0.25, 0.25, 0.4, 0.6]),
        obs=np.array([0, 1]),
        source=np.array([0, 0]),
        layer=np.array(["", ""]),
        edit=np.array([0, 0]),
        segments=(R.Segment("human", 2),),
    )
    vi = R.verifier_inputs(text, k=3)
    np.testing.assert_array_equal(vi.top_ids[0], [10, 20, 30])
    np.testing.assert_array_equal(vi.top_ids[1], [3, 7, -1])
    np.testing.assert_array_equal(vi.top_p[1], [0.6, 0.4, 0.0])
    np.testing.assert_array_equal(vi.top_count, [3, 2])
    np.testing.assert_array_equal(vi.tokens, [50, 3])


def test_verifier_inputs_general_slots_match_wins_with_true_key() -> None:
    text = R.replay_message(BANK, 120, OWNER, P, np.random.default_rng(39))
    vi = R.verifier_inputs(text)
    plan = plan_slots(vi.tokens, OWNER_KEYS, P)
    a = np.flatnonzero(plan.layer == "A")
    assert a.size > 15
    for i in a:
        t = int(plan.pos[i])
        x = int(vi.tokens[t])
        cs = match_candidates(*vi.top(t), x, float(vi.p_hat[t]))
        ctx = tuple(plan.ctx[i].tolist())
        u = slot_uniforms(OWNER_KEYS.K_A, "A", ctx, np.array([0]), cs.ids)
        assert match_indicator(cs.q, cs.ids, x, u).tolist() == [True]


def test_replay_text_rejects_inconsistent_arrays() -> None:
    good = dict(
        ptr=np.array([0, 2]),
        ids=np.array([1, 2]),
        probs=np.array([0.5, 0.5]),
        obs=np.array([0]),
        source=np.array([0]),
        layer=np.array([""]),
        edit=np.array([0]),
        segments=(R.Segment("human", 1),),
    )
    R.ReplayText(**good)
    for change, match in [
        ({"ptr": np.array([1, 2])}, "ptr"),
        ({"probs": np.array([0.5, 0.6])}, "sum to 1"),
        ({"obs": np.array([2])}, "obs"),
        ({"source": np.array([1])}, "source"),
        ({"layer": np.array(["Z"])}, "layer"),
        ({"edit": np.array([1])}, "edited"),
        ({"ids": np.array([1, 2**31])}, "ids"),
    ]:
        with pytest.raises(ValueError, match=match):
            R.ReplayText(**{**good, **change})


def test_verifier_inputs_rejects_misaligned_arrays() -> None:
    z = np.zeros(2)
    with pytest.raises(ValueError, match="\\(n,\\)"):
        R.VerifierInputs(z, np.zeros(3), np.zeros((2, 4)), np.zeros((2, 4)), z)
    with pytest.raises(ValueError, match="top_ids"):
        R.VerifierInputs(z, z, np.zeros((2, 4)), np.zeros((2, 3)), z)
    with pytest.raises(ValueError, match="top_count"):
        R.VerifierInputs(z, z, np.zeros((2, 4)), np.zeros((2, 4)), z + 5)
