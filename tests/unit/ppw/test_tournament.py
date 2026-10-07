from __future__ import annotations

import ast
import dataclasses
import math
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest
from scipy import stats

from senior_design_ai_safety.ppw import keys as K
from senior_design_ai_safety.ppw import tournament as T
from senior_design_ai_safety.ppw.params import PPWParams
from senior_design_ai_safety.ppw.prf import slot_words
from senior_design_ai_safety.ppw.slots import plan_slots

MASTER = bytes(range(32))
P = PPWParams()
KEYS = K.keyset_keyring(MASTER, 0, K.Role.RECIPIENT)
CFG = T.TournamentConfig()
PKG = Path(__file__).resolve().parents[3] / "src" / "senior_design_ai_safety"
BANNED = {"torch", "transformers", "datasets", "peft", "trl", "vllm", "wandb"}


def _exact_counts(weights: tuple[int, ...], n: int) -> list[int]:
    poly = {0: 1}
    for w in weights:
        nxt: dict[int, int] = {}
        for k, c in poly.items():
            for i in range(n + 1):
                nxt[k + w * i] = nxt.get(k + w * i, 0) + c * math.comb(n, i)
        poly = nxt
    return [poly.get(k, 0) for k in range(max(poly) + 1)]


def _exact_log(num: int, bits: int) -> float:
    ratio = Fraction(num, 2**bits)
    if ratio > 1e-300:
        return math.log(ratio)
    return math.log(num) - bits * math.log(2.0)


def _exact_log_tails(weights: tuple[int, ...], n: int) -> list[float]:
    counts = _exact_counts(weights, n)
    tails, acc = [0.0] * len(counts), 0
    for g in range(len(counts) - 1, -1, -1):
        acc += counts[g]
        tails[g] = _exact_log(acc, n * len(weights))
    return tails


def _generate(
    address: int,
    steps: int = 250,
    cfg: T.TournamentConfig = CFG,
    keys: K.KeyRing = KEYS,
    seed: int = 0,
    params: PPWParams = P,
) -> T.TournamentState:
    state = T.TournamentState(
        keys, params, cfg, address, np.random.default_rng(seed)
    )
    rng = np.random.default_rng(seed + 1000)
    for _ in range(steps):
        p = rng.dirichlet(np.full(20, 0.3))
        ids = rng.choice(2**31, 20, replace=False)
        T.sample_step(p, state, ids)
    return state


def _db(seed: int, n: int = 2000) -> np.ndarray:
    return np.random.default_rng(seed).choice(2**32, n, replace=False)


def _evidence(
    bits_p: np.ndarray, cfg: T.TournamentConfig
) -> T.TournamentEvidence:
    n = bits_p.shape[0]
    return T.TournamentEvidence(
        cfg,
        np.arange(n, dtype=np.int64),
        np.zeros((n, cfg.n_A), np.uint8),
        np.zeros((n, cfg.n_O), np.uint8),
        bits_p.astype(np.uint8),
    )


def _planted(n: int, address: int, hits: tuple[int, ...]) -> np.ndarray:
    """(n, 4, 256) bits: hits[j] ones at the address byte, none elsewhere."""
    bits = np.zeros((n, 4, 256), np.uint8)
    for j, b in enumerate(T.address_bytes(address)):
        bits[: hits[j], j, b] = 1
    return bits


# --- layering -------------------------------------------------------------


@pytest.mark.parametrize("name", ["tournament", "tilt"])
def test_module_imports_no_heavy_or_io(name: str) -> None:
    tree = ast.parse((PKG / "ppw" / f"{name}.py").read_text())
    mods = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            mods += [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module:
            mods.append(node.module)
    assert not [
        m for m in mods if m.split(".")[0] in BANNED or m.endswith("_io")
    ]


# --- config and encodings -------------------------------------------------


@pytest.mark.parametrize(
    "alloc", [(2, 3, 20), (0, 0, 32), (8, 0, 0), (4, 3, 20), (4, 4, 12)]
)
def test_config_draft_allocations_valid(alloc: tuple[int, int, int]) -> None:
    cfg = T.TournamentConfig(*alloc)
    assert cfg.n_rounds == sum(alloc)
    assert [len(cfg.rounds(x)) for x in "AOP"] == list(alloc)
    assert cfg.round_weights().tolist() == [1] * sum(alloc)


@pytest.mark.parametrize(
    "kw",
    [
        {"n_P": 18},
        {"n_A": 0, "n_O": 0, "n_P": 0},
        {"n_A": -1},
        {"weights": (1,) * 24},
        {"weights": (0,) + (1,) * 24},
        {"n_A": True},
    ],
)
def test_config_invalid_raises(kw: dict) -> None:
    with pytest.raises((ValueError, TypeError)):
        T.TournamentConfig(**kw)


def test_private_etas_default_encode_round_byte_value() -> None:
    eta = T.private_etas(CFG)
    assert eta.shape == (20, 256) and eta.dtype == np.uint64
    assert int(eta[0, 7]) == (5 << 40) | (0 << 32) | 7
    assert int(eta[1, 255]) == (6 << 40) | (1 << 32) | 255
    assert int(eta[19, 0]) == (24 << 40) | (3 << 32)
    assert T.private_byte_index(CFG).tolist() == [0, 1, 2, 3] * 5
    assert np.unique(eta).size == eta.size


def test_address_bytes_little_end() -> None:
    assert T.address_bytes(0x9A3F21C7).tolist() == [0xC7, 0x21, 0x3F, 0x9A]


# --- tournament update ----------------------------------------------------


def test_tournament_update_guide_golden() -> None:
    q = T.tournament_update([0.4, 0.3, 0.2, 0.1], [[0, 1, 1, 0]])
    np.testing.assert_allclose(q, [0.2, 0.45, 0.3, 0.05], rtol=0, atol=1e-15)


def test_tournament_update_equals_literal_synthid_loop() -> None:
    rng = np.random.default_rng(0)
    for _ in range(50):
        p = rng.dirichlet(np.full(30, 0.4))
        p[rng.integers(30, size=3)] = 0.0
        p /= p.sum()
        g = rng.integers(0, 2, size=(25, 30))
        ref = p.copy()
        for row in g:
            ref = ref * (1 + row - (row * ref).sum())
        q = T.tournament_update(p, g)
        np.testing.assert_allclose(q, ref, rtol=1e-12, atol=1e-15)
        assert abs(q.sum() - 1.0) < 1e-12
        assert np.all(q >= 0) and np.all(q[p == 0] == 0)


def test_tournament_update_matches_exact_rationals_relative() -> None:
    rng = np.random.default_rng(4)
    p = rng.dirichlet(np.full(8, 0.3))
    g = rng.integers(0, 2, size=(8, 8))
    ref = [Fraction(float(x)) for x in p / p.sum()]
    for row in g:
        gbar = sum(r for r, b in zip(ref, row, strict=True) if b)
        ref = [r * (1 + int(b) - gbar) for r, b in zip(ref, row, strict=True)]
    q = T.tournament_update(p / p.sum(), g)
    np.testing.assert_allclose(q, [float(r) for r in ref], rtol=1e-13, atol=0)


def test_tournament_update_all_ones_round_is_identity() -> None:
    p = np.array([0.5, 0.25, 0.25])
    np.testing.assert_array_equal(
        T.tournament_update(p, np.ones((3, 3), int)), p
    )
    np.testing.assert_array_equal(
        T.tournament_update(p, np.zeros((2, 3), bool)), p
    )


@pytest.mark.parametrize(
    "p, g",
    [
        ([0.5, 0.5], [[0, 2]]),
        ([0.5, 0.5], [0, 1]),
        ([0.5, 0.5], [[0, 1, 1]]),
        ([0.5, 0.6], [[0, 1]]),
        ([0.5, np.nan], [[0, 1]]),
        ([0.5, 0.5], [[0.0, 1.0]]),
    ],
)
def test_tournament_update_invalid_inputs_raise(p: list, g: list) -> None:
    with pytest.raises(ValueError):
        T.tournament_update(p, g)


def test_match_rate_one_round_identity_and_mc() -> None:
    rng = np.random.default_rng(2)
    for _ in range(200):
        p = rng.dirichlet(np.full(12, 0.5))
        g = rng.integers(0, 2, size=(1, 12))
        gbar = float(p @ g[0])
        q = T.tournament_update(p, g)
        assert abs(float(q @ g[0]) - (2 * gbar - gbar**2)) < 1e-14
    p = rng.dirichlet(np.full(12, 0.5))
    g = np.array([[1, 0] * 6])
    gbar = float(p @ g[0])
    draws = rng.choice(12, size=40000, p=T.tournament_update(p, g))
    target = 2 * gbar - gbar**2
    sigma = math.sqrt(target * (1 - target) / draws.size)
    assert abs(g[0][draws].mean() - target) < 4 * sigma


def test_keyed_bits_uniform_p_match_rate_equals_synthid() -> None:
    v = 8
    ids = np.arange(v)
    rng = np.random.default_rng(3)
    rates = []
    for _ in range(1500):
        ctx = tuple(int(c) for c in rng.integers(0, 2**31, 2))
        g = T.round_bits(KEYS, P, CFG, ctx, ids, 0x01020304)
        gbar = g.mean(axis=1)
        rates.append(2 * gbar - gbar**2)
    rates = np.concatenate(rates)
    target = 0.75 - 0.25 / v
    assert abs(rates.mean() - target) < 4 * rates.std() / math.sqrt(rates.size)


# --- binomial and weighted nulls ------------------------------------------


@pytest.mark.parametrize(
    "k, n", [(3, 10), (60, 100), (1, 1), (7, 7), (4500, 5000), (1, 2000)]
)
def test_log_binom_tail_matches_exact_integers(k: int, n: int) -> None:
    exact = _exact_log(sum(math.comb(n, i) for i in range(k, n + 1)), n)
    assert T.log_binom_tail(k, n) == pytest.approx(exact, rel=1e-12, abs=1e-14)


def test_log_binom_tail_edges() -> None:
    assert T.log_binom_tail(0, 10) == 0.0
    assert T.log_binom_tail(-3, 10) == 0.0
    assert T.log_binom_tail(11, 10) == -math.inf
    assert T.log_binom_tail(0, 0) == 0.0
    assert T.log_binom_tail(1, 0) == -math.inf
    assert T.log_binom_tail(10, 10) == -10 * math.log(2.0)
    assert T.log_binom_tail(9000, 10000) > -math.inf


def test_log_binom_tail_is_ge_not_gt_scipy_convention() -> None:
    for k in (1, 5, 9):
        assert T.log_binom_tail(k, 12) == pytest.approx(
            float(stats.binom.logsf(k - 1, 12, 0.5)), rel=1e-12
        )


def test_weighted_null_spec_golden() -> None:
    pmf = T.weighted_null_pmf((1, 2), 2)
    np.testing.assert_allclose(pmf * 16, [1, 2, 3, 4, 3, 2, 1], atol=1e-13)
    assert T.log_weighted_tail(5, (1, 2), 2) == pytest.approx(
        math.log(3 / 16), rel=1e-13
    )


@pytest.mark.parametrize(
    "weights, n",
    [((1, 3, 8, 2), 30), ((2, 5, 5, 7, 1), 20), ((1, 2), 300), ((4, 6), 25)],
)
def test_log_weighted_tail_matches_exact_integers(
    weights: tuple[int, ...], n: int
) -> None:
    exact = _exact_log_tails(weights, n)
    for g in range(len(exact)):
        got = T.log_weighted_tail(g, weights, n)
        assert got == pytest.approx(exact[g], rel=1e-11, abs=1e-12)
    assert T.log_weighted_tail(len(exact), weights, n) == -math.inf
    assert exact[-1] < -30


def test_log_weighted_tail_unit_and_single_weights_reduce_to_binomial() -> None:
    for g in (0, 40, 61, 120):
        assert T.log_weighted_tail(g, (1,) * 4, 30) == T.log_binom_tail(g, 120)
        assert T.log_weighted_tail(g, (3,) * 2, 30) == T.log_binom_tail(
            -(-g // 3), 60
        )


def test_log_weighted_tail_deep_tail_no_underflow() -> None:
    w = (1, 2, 3, 4, 5, 6, 7, 8) * 2 + (3, 3, 5, 5)
    lp = T.log_weighted_tail(8000, w, 100)
    assert -2000 < lp < -500


def test_log_weighted_tail_empty_and_invalid() -> None:
    assert T.log_weighted_tail(0, (), 10) == 0.0
    assert T.log_weighted_tail(1, (1, 2), 0) == -math.inf
    with pytest.raises(ValueError):
        T.log_weighted_tail(3, (1, 0), 5)
    with pytest.raises(ValueError):
        T.log_weighted_tail(3, (1, 2), -1)


def test_quantized_round_weights_scaled_logits() -> None:
    q = (0.9, 0.75, 0.6, 0.5, 0.4)
    assert T.quantized_round_weights(q) == (8, 4, 1, 1, 1)
    assert T.quantized_round_weights((0.7, 0.7)) == (8, 8)


@pytest.mark.parametrize("q", [(0.5, 0.4), (0.9, 1.0), (0.9, 0.0), ()])
def test_quantized_round_weights_invalid_raises(q: tuple) -> None:
    with pytest.raises(ValueError):
        T.quantized_round_weights(q)


# --- sampler and evidence -------------------------------------------------


def test_sampler_positions_match_verifier_and_bits_agree() -> None:
    addr = 0x9A3F21C7
    state = _generate(addr, steps=80)
    ev = T.tournament_evidence(state.tokens, KEYS, P, CFG)
    plan = plan_slots(state.tokens, KEYS, P)
    embedded = [t for t, e in enumerate(state.embedded) if e]
    assert embedded == ev.pos.tolist() == plan.pos.tolist()
    matches = T.round_matches(ev, addr)
    assert matches.shape == (ev.n, 25)
    for i, t in enumerate(ev.pos):
        ctx = tuple(state.tokens[t - 2 : t])
        g = T.round_bits(KEYS, P, CFG, ctx, [state.tokens[t]], addr)
        assert g[:, 0].tolist() == matches[i].tolist()


def test_round_bits_are_prf_lsb_with_spec_etas() -> None:
    ctx, ids, addr = (1000, 2000), np.array([0, 1, 151935]), 0x9A3F21C7
    g = T.round_bits(KEYS, P, CFG, ctx, ids, addr)
    a = slot_words(KEYS.K_A, "A", ctx, 1, ids) & np.uint64(1)
    o = slot_words(KEYS.K_O, "O", ctx, 3, ids) & np.uint64(1)
    eta = (7 << 40) | (2 << 32) | 0x3F
    pr = slot_words(KEYS.K_P_race, "P", ctx, eta, ids) & np.uint64(1)
    assert g.shape == (25, 3) and g.dtype == np.uint8
    assert g[1].tolist() == a.tolist()
    assert g[3].tolist() == o.tolist()
    assert g[7].tolist() == pr.tolist()


def test_sampler_deterministic_and_skips_repeated_contexts() -> None:
    s1, s2 = _generate(5, steps=60, seed=4), _generate(5, steps=60, seed=4)
    assert s1.tokens == s2.tokens
    state = T.TournamentState(KEYS, P, CFG, 5, np.random.default_rng(0))
    for _ in range(12):
        T.sample_step([0.5, 0.5], state, [5, 6])
    ctxs = [tuple(state.tokens[t - 2 : t]) for t in range(2, 12)]
    flags = state.embedded[2:]
    assert flags == [c not in ctxs[:i] for i, c in enumerate(ctxs)]
    assert state.embedded[:2] == [False, False]


def test_sampler_special_id_in_context_plain() -> None:
    state = T.TournamentState(
        KEYS, P, CFG, 5, np.random.default_rng(0), special_ids=frozenset({7})
    )
    for _ in range(3):
        T.sample_step([1.0], state, [7])
    assert state.embedded == [False, False, False]
    assert state.seen == {(7, 7)}


def test_state_missing_or_token_org_key_raises() -> None:
    no_org = dataclasses.replace(KEYS, K_O=None, org_mode=None)
    with pytest.raises(ValueError):
        T.TournamentState(no_org, P, CFG, 1, np.random.default_rng(0))
    T.TournamentState(
        no_org, P, T.TournamentConfig(0, 0, 32), 1, np.random.default_rng(0)
    )
    tok = K.keyset_keyring(MASTER, 0, K.Role.RECIPIENT, K.OrgMode.TOKEN)
    with pytest.raises(ValueError):
        T.TournamentState(tok, P, CFG, 1, np.random.default_rng(0))
    with pytest.raises(ValueError):
        T.TournamentState(KEYS, P, CFG, 2**32, np.random.default_rng(0))


def test_aes_prf_generator_and_verifier_agree() -> None:
    pytest.importorskip("cryptography")
    p_aes = dataclasses.replace(P, prf="aes")
    state = _generate(77, steps=40, params=p_aes)
    ev = T.tournament_evidence(state.tokens, KEYS, p_aes, CFG)
    ev_mix = T.tournament_evidence(state.tokens, KEYS, P, CFG)
    t = int(ev.pos[0])
    g = T.round_bits(
        KEYS, p_aes, CFG, state.tokens[t - 2 : t], [state.tokens[t]], 77
    )
    assert g[:, 0].tolist() == T.round_matches(ev, 77)[0].tolist()
    assert not np.array_equal(ev.bits_P, ev_mix.bits_P)


# --- detection ------------------------------------------------------------


def test_null_counts_binomial_calibrated() -> None:
    rng = np.random.default_rng(5)
    db = _db(6, 500)
    lp = {"A": [], "O": [], "P": [], "fa": []}
    ones = total = 0
    for i in range(300):
        tokens = rng.integers(0, 2**31, size=30)
        keys = K.keyset_keyring(MASTER, i % 20, K.Role.RECIPIENT)
        ev = T.tournament_evidence(tokens, keys, P, CFG)
        lp["A"].append(T.layer_log_p(ev, "A"))
        lp["O"].append(T.layer_log_p(ev, "O"))
        m = T.round_matches(ev, int(db[i]))
        lp["P"].append(T.log_binom_tail(int(m[:, 5:].sum()), m[:, 5:].size))
        lp["fa"].append(T.decode_db(ev, db, P).log_fa)
        ones += int(ev.bits_P.sum()) + int(m[:, :5].sum())
        total += ev.bits_P.size + m[:, :5].size
    assert abs(ones / total - 0.5) < 4 * 0.5 / math.sqrt(total)
    for alpha in (0.1, 0.02):
        sigma = math.sqrt(alpha * (1 - alpha) / 300)
        for name in ("A", "O", "P", "fa"):
            freq = np.mean(np.array(lp[name]) <= math.log(alpha))
            assert freq <= alpha + 4 * sigma, (name, alpha, freq)


def test_end_to_end_db_and_blind_decoding_recover_address() -> None:
    db = _db(7)
    addr = int(db[123])
    state = _generate(addr, steps=250, seed=8)
    ev = T.tournament_evidence(state.tokens, KEYS, P, CFG)
    assert ev.n == 248
    assert T.layer_log_p(ev, "A") < math.log(P.alpha_A)
    assert T.layer_log_p(ev, "O") < math.log(P.alpha_O)
    d = T.decode_db(ev, db, P)
    assert (d.status, d.address, d.row) == (T.Status.AUTHENTICATED, addr, 123)
    assert d.log_fa == pytest.approx(d.log_p + math.log(2000))
    assert d.log_fa < math.log(1e-20) and d.log_conf < math.log(1e-12)
    b = T.decode_blind(ev, db, P)
    assert (b.status, b.address, b.row) == (T.Status.AUTHENTICATED, addr, 123)
    assert b.log_fa == pytest.approx(b.log_p + 32 * math.log(2.0))


def test_blind_decoding_miss_is_invalid() -> None:
    db = _db(7)
    addr = int(db[123])
    ev = T.tournament_evidence(
        _generate(addr, steps=250, seed=8).tokens, KEYS, P, CFG
    )
    b = T.decode_blind(ev, np.delete(db, 123), P)
    assert (b.status, b.address, b.row, b.log_conf) == (
        T.Status.INVALID,
        addr,
        None,
        0.0,
    )


def test_foreign_owner_text_not_authenticated() -> None:
    db = _db(7)
    other = K.keyset_keyring(MASTER, 0, K.Role.COLLEAGUE)
    tokens = _generate(int(db[5]), steps=250, keys=other, seed=9).tokens
    ev = T.tournament_evidence(tokens, KEYS, P, CFG)
    d = T.decode_db(ev, db, P)
    assert d.status is not T.Status.AUTHENTICATED
    assert d.log_fa > math.log(P.alpha_FA)
    assert T.layer_log_p(ev, "O") < math.log(P.alpha_O)
    assert T.decode_blind(ev, db, P).status is T.Status.INVALID


def test_weighted_detection_recovers_address() -> None:
    db = _db(7)
    addr = int(db[9])
    q = T.round_matches(
        T.tournament_evidence(
            _generate(int(db[1]), seed=10).tokens, KEYS, P, CFG
        ),
        int(db[1]),
    ).mean(axis=0)
    cfg_w = dataclasses.replace(CFG, weights=T.quantized_round_weights(q))
    assert max(cfg_w.weights) == 8 and min(cfg_w.weights) >= 1
    ev = T.tournament_evidence(
        _generate(addr, steps=150, seed=11).tokens, KEYS, P, cfg_w
    )
    d = T.decode_db(ev, db, P)
    assert (d.status, d.address) == (T.Status.AUTHENTICATED, addr)


def test_confusion_bound_hand_computed() -> None:
    cfg = T.TournamentConfig(0, 0, 4)
    a = 0x04030201
    ev = _evidence(_planted(10, a, (10, 9, 8, 7)), cfg)
    db = [a, 0x04030299, 0x04039999, 0x99999999, 0x99030201]
    d = T.decode_db(ev, db, P)
    assert (d.address, d.row) == (a, 0)
    tail = T.log_binom_tail
    assert d.log_p == pytest.approx(tail(34, 40))
    assert d.log_fa == pytest.approx(tail(34, 40) + math.log(5))
    terms = [tail(10, 10), tail(19, 20), tail(34, 40), tail(7, 10)]
    expected = math.log(sum(math.exp(x) for x in terms))
    assert d.log_conf == pytest.approx(expected, rel=1e-12)


def test_confusion_bound_single_record_is_minus_inf() -> None:
    cfg = T.TournamentConfig(0, 0, 4)
    ev = _evidence(_planted(10, 1, (10, 10, 10, 10)), cfg)
    d = T.decode_db(ev, [1], P)
    assert d.log_conf == -math.inf and d.log_fa == -40 * math.log(2.0)
    assert d.status is T.Status.AUTHENTICATED


@pytest.mark.parametrize(
    "hits, status",
    [
        ((40, 40, 40, 40), T.Status.AUTHENTICATED),
        ((30, 30, 29, 29), T.Status.LIKELY),
        ((22, 22, 22, 22), T.Status.ABSTAIN),
    ],
)
def test_decode_db_status_thresholds(hits: tuple, status: T.Status) -> None:
    cfg = T.TournamentConfig(0, 0, 4)
    a = 0x0A0B0C0D
    d = T.decode_db(_evidence(_planted(40, a, hits), cfg), [a, 7, 9], P)
    assert d.status is status
    if status is T.Status.LIKELY:
        assert math.log(1e-9) < d.log_fa <= math.log(1e-3)


def test_decode_ties_lowest_row_and_value() -> None:
    cfg = T.TournamentConfig(0, 0, 4)
    ev = _evidence(np.zeros((5, 4, 256), np.uint8), cfg)
    d = T.decode_db(ev, [9, 3, 7], P)
    assert (d.row, d.address, d.log_p, d.status) == (0, 9, 0.0, "abstain")
    b = T.decode_blind(ev, [0, 3], P)
    assert (b.address, b.row, b.status) == (0, 0, T.Status.ABSTAIN)


def test_decode_invalid_inputs_raise() -> None:
    ev = _evidence(np.zeros((5, 4, 256), np.uint8), T.TournamentConfig(0, 0, 4))
    with pytest.raises(ValueError):
        T.decode_db(ev, [1, 1], P)
    with pytest.raises(ValueError):
        T.decode_db(ev, [], P)
    with pytest.raises(ValueError):
        T.decode_db(ev, [2**32], P)
    ev_a = T.tournament_evidence(
        [1, 2, 3, 4], KEYS, P, T.TournamentConfig(8, 0, 0)
    )
    with pytest.raises(ValueError):
        T.decode_db(ev_a, [1], P)
    with pytest.raises(ValueError):
        T.layer_log_p(ev_a, "O")
    with pytest.raises(ValueError):
        T.layer_log_p(ev_a, "P")


def test_empty_message_null_evidence() -> None:
    ev = T.tournament_evidence([3, 4], KEYS, P, CFG)
    assert ev.n == 0 and ev.bits_P.shape == (0, 20, 256)
    assert T.layer_log_p(ev, "A") == 0.0
    assert T.decode_db(ev, [5, 6], P).status is T.Status.ABSTAIN
