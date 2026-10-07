from __future__ import annotations

import ast
import itertools
import math
from pathlib import Path

import numpy as np
import pytest

from senior_design_ai_safety.ppw import decode_private as DP
from senior_design_ai_safety.ppw import keys as K
from senior_design_ai_safety.ppw.codeword import build_index
from senior_design_ai_safety.ppw.org_token import random_tag_acceptance_bound
from senior_design_ai_safety.ppw.params import PPWParams
from senior_design_ai_safety.ppw.stats import (
    log_gamma_sf_int,
    log_p_lr,
    log_p_match,
)

TEXT, LR, MATCH = DP.Statistic.TEXT, DP.Statistic.LR, DP.Statistic.MATCH


def _random_index(
    rng: np.random.Generator, n: int, k: int, width: int, n_nonces: int
) -> DP.DecodeIndex:
    base = rng.integers(0, 1 << width, (n, k))
    mask = rng.integers(0, 1 << width, (n_nonces, k))
    return DP.index_from_chunks(base, mask, width)


def _all_scores(T: np.ndarray, dix: DP.DecodeIndex) -> np.ndarray:
    out = np.empty((dix.n_nonces, dix.n_records))
    for nu in range(dix.n_nonces):
        for r in range(dix.n_records):
            c = dix.chunks_of(r, nu)
            s = T[0, c[0]]
            for j in range(1, dix.n_chunks):
                s = s + T[j, c[j]]
            out[nu, r] = s
    return out


def _direct_patterns(cws: np.ndarray, row: int, dix: DP.DecodeIndex) -> dict:
    out: dict[tuple[int, ...], int] = {}
    nn = dix.n_nonces
    for r in range(dix.n_records):
        if r == row:
            continue
        for nus in itertools.product(range(nn), repeat=len(cws)):
            pat = []
            for c, nu in zip(cws, nus, strict=True):
                own = dix.chunks_of(r, nu)
                pat.append(sum(1 << j for j in range(len(c)) if own[j] == c[j]))
            out[tuple(pat)] = out.get(tuple(pat), 0) + 1
    return out


# --- index ------------------------------------------------------------------


def test_decode_index_record_index_matches_inverted_lists() -> None:
    p = PPWParams(K=4, width=12, k_P=2)
    keys = K.keyset_keyring(bytes(range(32)), 0, K.Role.RECIPIENT)
    addr = np.random.default_rng(0).choice(2**32, 500, replace=False)
    idx = build_index(addr, keys, p)
    dix = DP.decode_index(idx, p)
    assert (dix.n_records, dix.n_chunks, dix.n_nonces) == (500, 4, 4)
    for j in range(4):
        for v in np.unique(idx.base_chunks[:, j])[:50]:
            csr = dix.order[j, dix.offsets[j, v] : dix.offsets[j, v + 1]]
            assert sorted(csr.tolist()) == sorted(idx.rows(j, v).tolist())
    np.testing.assert_array_equal(
        dix.chunks_of(7, 3), idx.base_chunks[7] ^ idx.mask_chunks[3]
    )
    assert dix.address_of(7) == int(addr[7])


def test_decode_index_param_mismatch_raises() -> None:
    p = PPWParams(K=4, width=12, k_P=2)
    keys = K.keyset_keyring(bytes(range(32)), 0, K.Role.RECIPIENT)
    idx = build_index(np.arange(10), keys, p)
    with pytest.raises(ValueError, match="chunking"):
        DP.decode_index(idx, PPWParams(k_P=2))
    with pytest.raises(ValueError, match="nonces"):
        DP.decode_index(idx, PPWParams(K=4, width=12, k_P=3))


@pytest.mark.parametrize(
    ("base", "mask", "width", "msg"),
    [
        ([[0, 64]], [[0, 0]], 6, "outside"),
        ([[0, 1]], [[0, 0], [1, 1], [2, 2]], 6, "power of two"),
        ([[0, 1]], [[0]], 6, "chunk counts"),
        ([[0, 1]], [[0, 0]], 17, "width"),
    ],
)
def test_index_from_chunks_invalid_raises(base, mask, width, msg) -> None:
    with pytest.raises(ValueError, match=msg):
        DP.index_from_chunks(np.array(base), np.array(mask), width)


# --- exact decoding ---------------------------------------------------------


def test_decode_ta_equals_bruteforce_on_200_random_instances() -> None:
    rng = np.random.default_rng(24)
    kinds = ("normal", "integer", "constant", "sparse")
    for trial in range(200):
        k = int(rng.integers(2, 5))
        width = int(rng.integers(2, 7))
        n = int(rng.integers(1, 120))
        nn = int(2 ** rng.integers(0, 4))
        dix = _random_index(rng, n, k, width, nn)
        kind = kinds[trial % 4]
        shape = (k, 1 << width)
        if kind == "normal":
            T = rng.standard_normal(shape)
        elif kind == "integer":
            T = rng.integers(0, 3, shape).astype(float)
        elif kind == "constant":
            T = np.zeros(shape)
        else:
            T = np.where(rng.random(shape) < 0.05, rng.random(shape), 0.0)
        ta = DP.decode_ta(T, dix, start_depth=int(rng.integers(1, 4)))
        bf = DP.decode_bruteforce(T, dix)
        assert ta == bf, (trial, kind)
        scores = _all_scores(T, dix)
        assert bf.score == scores.max()
        flat = int(np.flatnonzero(scores.ravel() == scores.max())[0])
        assert (bf.nonce, bf.row) == divmod(flat, n)


def test_decode_ta_full_size_planted_matches_bruteforce() -> None:
    rng = np.random.default_rng(3)
    dix = _random_index(rng, 20000, 3, 16, 256)
    for signal in (0.0, 40.0):
        T = rng.gamma(8.0, size=(3, 1 << 16))
        c = dix.chunks_of(1234, 77)
        T[np.arange(3), c] += signal
        ta = DP.decode_ta(T, dix)
        assert ta == DP.decode_bruteforce(T, dix)
        if signal:
            assert (ta.row, ta.nonce) == (1234, 77)


def test_decode_tie_breaks_to_lowest_nonce_then_row() -> None:
    base = np.array([[1, 2], [1, 2], [0, 0]])
    mask = np.array([[0, 0], [0, 0]])
    dix = DP.index_from_chunks(base, mask, 2)
    T = np.zeros((2, 4))
    T[0, 1] = T[1, 2] = 1.0
    for method in DP.DECODE_METHODS:
        assert DP.decode(T, dix, method) == DP.Hypothesis(2.0, 0, 0)


def test_decode_tables_validation_raises() -> None:
    dix = _random_index(np.random.default_rng(0), 5, 2, 3, 2)
    with pytest.raises(ValueError, match="tables"):
        DP.decode_ta(np.zeros((3, 8)), dix)
    with pytest.raises(ValueError, match="finite"):
        DP.decode_bruteforce(np.full((2, 8), np.nan), dix)
    with pytest.raises(ValueError, match="method"):
        DP.decode(np.zeros((2, 8)), dix, "beam")


def test_nonce_scores_equal_hypothesis_scores() -> None:
    rng = np.random.default_rng(1)
    dix = _random_index(rng, 30, 3, 5, 8)
    T = rng.standard_normal((3, 32))
    np.testing.assert_array_equal(
        DP.nonce_scores(T, dix, 4), _all_scores(T, dix)[:, 4]
    )


# --- competitor counts ------------------------------------------------------


def test_subset_counts_direct_equals_moebius_and_sums() -> None:
    rng = np.random.default_rng(25)
    for _ in range(30):
        k = int(rng.integers(2, 5))
        width = int(rng.integers(1, 4))
        n = int(rng.integers(2, 40))
        nn = int(2 ** rng.integers(0, 3))
        dix = _random_index(rng, n, k, width, nn)
        row, nu = int(rng.integers(n)), int(rng.integers(nn))
        c = dix.chunks_of(row, nu)
        counts = DP.subset_counts(c, row, dix)
        assert counts.sum() == (n - 1) * nn
        direct = _direct_patterns(c[None], row, dix)
        assert counts.tolist() == [direct.get((s,), 0) for s in range(1 << k)]
        n_ge = np.zeros(1 << k, dtype=np.int64)
        for t in range(1 << k):
            for r in range(n):
                if r == row:
                    continue
                for v in range(nn):
                    own = dix.chunks_of(r, v)
                    n_ge[t] += all(
                        own[j] == c[j] for j in range(k) if t >> j & 1
                    )
        moebius = [
            sum(
                (-1) ** (bin(t).count("1") - bin(s).count("1")) * n_ge[t]
                for t in range(1 << k)
                if t & s == s
            )
            for s in range(1 << k)
        ]
        assert counts.tolist() == moebius


@pytest.mark.parametrize("k_msgs", [2, 3])
def test_pattern_counts_multi_message_equals_direct(k_msgs: int) -> None:
    rng = np.random.default_rng(k_msgs)
    dix = _random_index(rng, 12, 3, 2, 4)
    row = 5
    cws = np.stack(
        [dix.chunks_of(row, int(rng.integers(4))) for _ in range(k_msgs)]
    )
    counts = DP.pattern_counts(cws, row, dix)
    assert counts.shape == (8,) * k_msgs
    assert counts.sum() == 11 * 4**k_msgs
    direct = _direct_patterns(cws, row, dix)
    for pat in itertools.product(range(8), repeat=k_msgs):
        assert counts[pat] == direct.get(pat, 0)


def test_pattern_counts_invalid_inputs_raise() -> None:
    dix = _random_index(np.random.default_rng(0), 5, 3, 4, 2)
    with pytest.raises(ValueError, match="outside"):
        DP.subset_counts(np.zeros(3, dtype=int), 5, dix)
    with pytest.raises(ValueError, match="codewords"):
        DP.pattern_counts(np.zeros((1, 2), dtype=int), 0, dix)


# --- tables and nulls -------------------------------------------------------


def test_chunk_tables_sums_and_subset() -> None:
    rows = np.arange(12.0).reshape(3, 4)
    tabs = DP.ChunkTables(TEXT, np.array([1, 0, 1]), rows, 2)
    np.testing.assert_array_equal(tabs.T, [[4, 5, 6, 7], [8, 10, 12, 14]])
    sub = tabs.subset(np.array([True, True, False]))
    np.testing.assert_array_equal(sub.T, [[4, 5, 6, 7], [0, 1, 2, 3]])
    np.testing.assert_array_equal(sub.slots, [0, 1])


@pytest.mark.parametrize(
    ("stat", "kw", "msg"),
    [
        (DP.Statistic.DUAL, {}, "one statistic"),
        (LR, {}, "need a"),
        (TEXT, {"a": np.ones(1)}, "take no a"),
        (MATCH, {"pi": np.ones(1) * 0.5}, "need w"),
    ],
)
def test_chunk_tables_bad_parameters_raise(stat, kw, msg) -> None:
    with pytest.raises(ValueError, match=msg):
        DP.ChunkTables(stat, np.zeros(1, dtype=int), np.zeros((1, 4)), 2, **kw)


def test_null_log_p_matches_stats_goldens() -> None:
    assert DP.null_log_p(TEXT, 5.0, 3) == pytest.approx(-2.082229267915721)
    assert DP.null_log_p(LR, -0.1, 1, a=np.array([1.0])) == pytest.approx(
        -1.4025850929940
    )
    pi, w = np.array([0.5, 0.2, 0.4]), np.array([2.0, 3.0, 1.0])
    assert DP.null_log_p(MATCH, 6.0, 3, pi=pi, w=w) == log_p_match(6.0, pi, w)
    assert DP.null_log_p(TEXT, 0.0, 0) == 0.0
    with pytest.raises(ValueError, match="DUAL"):
        DP.null_log_p(DP.Statistic.DUAL, 1.0, 1)


def test_log_p_null_union_of_parts_concatenates_slots() -> None:
    t1 = DP.ChunkTables(
        LR, np.array([0, 1]), np.zeros((2, 4)), 2, a=np.array([1.0, 3.0])
    )
    t2 = DP.ChunkTables(
        LR, np.array([0]), np.zeros((1, 4)), 2, a=np.array([9.0])
    )
    parts = [(t1, np.array([False, True])), (t2, np.array([True]))]
    assert DP.log_p_null(parts, -2.0, 8.0) == log_p_lr(
        2.0, np.array([3.0, 9.0])
    )


# --- bounds -----------------------------------------------------------------


def test_fa_arithmetic_matches_draft_levels() -> None:
    raw = 1e-9 / (1e5 * 256)
    assert raw == pytest.approx(3.90625e-17, rel=1e-15)
    assert random_tag_acceptance_bound(64) == 1.4901161193847656e-08
    dix = DP.index_from_chunks(
        np.zeros((1, 3), dtype=int), np.zeros((1, 3), dtype=int), 1
    )
    tabs = DP.ChunkTables(TEXT, np.array([0]), np.array([[30.0, 0.0]]), 3)
    for c_stat in (1, 2):
        d = DP.private_decode([tabs], dix, c_stat)
        assert d.log_p == pytest.approx(log_gamma_sf_int(30.0, 1))
        assert d.log_b_fa == pytest.approx(math.log(c_stat) + d.log_p)


def test_private_decode_hand_computed_bounds() -> None:
    base = np.array([[0, 0], [0, 1], [1, 1], [2, 3]])
    mask = np.array([[0, 0], [1, 2]])
    dix = DP.index_from_chunks(base, mask, 2)
    rows = np.zeros((4, 4))
    chunk = np.array([0, 0, 1, 1])
    rows[0, 0], rows[1, 0], rows[2, 0], rows[3, 0] = 5.0, 4.0, 6.0, 1.0
    tabs = DP.ChunkTables(TEXT, chunk, rows, 2)
    d = DP.private_decode([tabs], dix)
    assert (d.row, d.nonces) == (0, (0,))
    lp = log_gamma_sf_int(16.0, 4)
    assert d.log_p == pytest.approx(lp)
    assert d.log_b_fa == pytest.approx(math.log(8) + lp)
    assert d.counts == (4, 2, 0, 0)
    p_rest = log_gamma_sf_int(7.0, 2)
    expected = math.log(4 * math.exp(lp) + 2 * math.exp(p_rest))
    assert d.log_b_conf == pytest.approx(min(0.0, expected))


def test_private_decode_full_codeword_collision_abstains() -> None:
    dix = DP.index_from_chunks(
        np.array([[1, 2], [1, 2]]), np.array([[0, 0]]), 2
    )
    rows = np.zeros((4, 4))
    rows[:2, 1] = rows[2:, 2] = 30.0
    tabs = DP.ChunkTables(TEXT, np.array([0, 0, 1, 1]), rows, 2)
    d = DP.private_decode([tabs], dix)
    assert d.row == 0 and d.log_b_conf == 0.0 and d.log_b_fa < -30
    status, _, _ = DP.private_status([d], PPWParams())
    assert status is not DP.Status.AUTHENTICATED


def test_private_decode_no_slots_abstains_without_decoding() -> None:
    dix = _random_index(np.random.default_rng(0), 5, 3, 4, 2)
    tabs = DP.ChunkTables(TEXT, np.zeros(0, dtype=int), np.zeros((0, 16)), 3)
    d = DP.private_decode([tabs], dix)
    assert (d.row, d.n_slots, d.log_b_fa) == (None, 0, 0.0)
    assert DP.private_status([d], PPWParams()) == (
        DP.Status.ABSTAIN,
        None,
        False,
    )


def test_private_decode_joint_uses_best_nonce_per_message() -> None:
    rng = np.random.default_rng(9)
    dix = _random_index(rng, 50, 3, 4, 4)
    parts = []
    for nu in (1, 3):
        rows = np.zeros((6, 16))
        chunk = np.repeat(np.arange(3), 2)
        rows[np.arange(6), dix.chunks_of(7, nu)[chunk]] = 4.0
        parts.append(DP.ChunkTables(TEXT, chunk, rows, 3))
    d = DP.private_decode(parts, dix, row=7)
    assert d.nonces == (1, 3)
    assert d.log_p == pytest.approx(log_gamma_sf_int(48.0, 12))
    assert d.log_b_fa == pytest.approx(min(0.0, math.log(50 * 16) + d.log_p))
    assert sum(d.counts) == 49 * 16
    with pytest.raises(ValueError, match="row"):
        DP.private_decode(parts, dix)


def test_confusion_bound_calibrated_on_small_config_mc() -> None:
    rng = np.random.default_rng(26)
    k, width, n, nn, n_slots, trials = 3, 6, 300, 4, 24, 2000
    dix = _random_index(rng, n, k, width, nn)
    wrong, hits = 0, {0.1: 0, 0.01: 0}
    for _ in range(trials):
        row, nu = int(rng.integers(n)), int(rng.integers(nn))
        c = dix.chunks_of(row, nu)
        chunk = rng.integers(k, size=n_slots)
        u = rng.random((n_slots, 1 << width))
        p_t = rng.uniform(0.2, 0.6, n_slots)
        u[np.arange(n_slots), c[chunk]] = rng.random(n_slots) ** p_t
        tabs = DP.ChunkTables(TEXT, chunk, -np.log1p(-u), k)
        d = DP.private_decode([tabs], dix, method="bruteforce")
        if d.row != row:
            wrong += 1
            for alpha in hits:
                hits[alpha] += d.log_b_conf <= math.log(alpha)
    assert wrong / trials > 0.3
    for alpha, h in hits.items():
        sd = math.sqrt(alpha * (1 - alpha) / trials)
        assert h / trials <= alpha + 3 * sd


# --- statuses ---------------------------------------------------------------


def _dec(row, fa10, conf10, window=None, lw=0.0) -> DP.PrivateDecode:
    ln10 = math.log(10)
    return DP.PrivateDecode(
        LR, window, 10, row, None, (0,), 0.0, fa10 * ln10, conf10 * ln10, lw
    )


@pytest.mark.parametrize(
    ("decodes", "expected"),
    [
        ([_dec(1, -10, -7)], (DP.Status.AUTHENTICATED, 0, False)),
        ([_dec(1, -10, -5)], (DP.Status.LIKELY, 0, False)),
        ([_dec(1, -2, -9)], (DP.Status.ABSTAIN, 0, False)),
        ([_dec(1, -3.5, -9)], (DP.Status.LIKELY, 0, False)),
        ([_dec(1, -9.5, -7, lw=math.log(10))], (DP.Status.LIKELY, 0, False)),
        (
            [_dec(1, -5, -3), _dec(2, -12, -8, (0, 32))],
            (DP.Status.AUTHENTICATED, 1, False),
        ),
        (
            [_dec(1, -12, -8, (0, 32)), _dec(2, -11, -8, (16, 48))],
            (DP.Status.ABSTAIN, None, True),
        ),
        (
            [_dec(1, -12, -8, (0, 32)), _dec(2, -11, -8, (32, 64))],
            (DP.Status.AUTHENTICATED, 0, False),
        ),
        ([_dec(1, -12, -8), _dec(2, -11, -8)], (DP.Status.ABSTAIN, None, True)),
        (
            [_dec(3, -12, -8), _dec(3, -14, -8, (0, 32))],
            (DP.Status.AUTHENTICATED, 1, False),
        ),
    ],
)
def test_private_status_rules(decodes, expected) -> None:
    assert DP.private_status(decodes, PPWParams()) == expected


def test_statistic_components_and_multiplicity() -> None:
    assert DP.Statistic.DUAL.components == (LR, MATCH)
    assert DP.Statistic.DUAL.c_stat == 2
    assert TEXT.components == (TEXT,) and TEXT.c_stat == 1


@pytest.mark.parametrize("name", ["decode", "decode_private"])
def test_decode_modules_import_no_heavy_or_io(name: str) -> None:
    banned = {"torch", "transformers", "datasets", "vllm", "wandb"}
    path = Path(DP.__file__).with_name(f"{name}.py")
    mods = []
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            mods += [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module:
            mods.append(node.module)
    assert not [
        m for m in mods if m.split(".")[0] in banned or m.endswith("_io")
    ]
