from __future__ import annotations

import itertools
import math

import numpy as np
import pytest

from senior_design_ai_safety.ppw import localize as L
from senior_design_ai_safety.ppw import sampler as S
from senior_design_ai_safety.ppw.codeword import chunks, codeword
from senior_design_ai_safety.ppw.keys import derive_keyring, kdf
from senior_design_ai_safety.ppw.params import PPWParams
from senior_design_ai_safety.ppw.prf import ctx_seed, uniforms
from senior_design_ai_safety.ppw.slots import eta_chunk, plan_slots

MASTER = bytes(range(32))
KEYS = derive_keyring(kdf(MASTER, b"A"), MASTER)
P = PPWParams()
ADDR, NU = 0x9A3F21C7, 0x5D


def _golden_ell() -> np.ndarray:
    ell = np.zeros(60)
    ell[0:30:2] = 1.0
    ell[30:60:2] = -1.0
    return ell


def _brute_posterior(
    ell: np.ndarray, switch: float, prior: float
) -> np.ndarray:
    n = ell.size
    num, z = np.zeros(n), 0.0
    for path in itertools.product((0, 1), repeat=n):
        w = prior if path[0] else 1.0 - prior
        for t in range(1, n):
            w *= 1.0 - switch if path[t] == path[t - 1] else switch
        w *= math.exp(sum(ell[t] for t in range(n) if path[t]))
        z += w
        num += np.array(path) * w
    return num / z


def _null_mean(p_hat: float, B: float = 8.0) -> float:
    c, a = -math.log(p_hat), 1.0 / p_hat - 1.0
    return c - a + a * math.exp(-(c + B) / a)


def _owner_mean(p: float, B: float = 8.0) -> float:
    c, a1 = -math.log(p), 1.0 - p
    return c - a1 + a1 * math.exp(-(c + B) / a1)


def _splice(
    seed: int, n_own: int = 100, n_for: int = 100, vocab: int = 50
) -> tuple[list[int], np.ndarray, S.SamplerState]:
    rng = np.random.default_rng(seed)
    state = S.start_message(
        KEYS, P, ADDR, np.random.default_rng(seed + 1), nu_P=NU, nu_O=0
    )
    p_hat = []
    for _ in range(n_own):
        p = rng.dirichlet(np.full(vocab, 0.3))
        x = S.sample_step(p, state)
        p_hat.append(p[x])
    tokens = list(state.tokens)
    for _ in range(n_for):
        p = rng.dirichlet(np.full(vocab, 0.3))
        x = int(rng.choice(vocab, p=p))
        tokens.append(x)
        p_hat.append(p[x])
    return tokens, np.array(p_hat), state


def test_hmm_posterior_golden_toy_matches_spec() -> None:
    post = L.hmm_posterior(_golden_ell())
    assert post[0] == pytest.approx(0.9768379273202668, abs=1e-12)
    assert post[0] == pytest.approx(0.977, abs=5e-4)
    assert post[29] == pytest.approx(0.5, abs=1e-12)


def test_retained_mask_golden_toy_trims_to_0_20() -> None:
    post = L.hmm_posterior(_golden_ell())
    untrimmed = L.retained_mask(post, 0.9, trim=0)
    assert np.flatnonzero(untrimmed).tolist() == list(range(27))
    trimmed = L.retained_mask(post, 0.9, trim=6)
    assert np.flatnonzero(trimmed).tolist() == list(range(21))


def test_localize_all_zero_ell_half_posterior_nothing_retained() -> None:
    loc = L.localize(np.zeros(50), P)
    assert np.array_equal(loc.posterior, np.full(50, 0.5))
    assert not loc.retained.any()


def test_localize_golden_toy_uses_params() -> None:
    loc = L.localize(_golden_ell(), P)
    assert np.flatnonzero(loc.retained).tolist() == list(range(21))
    assert not loc.posterior.flags.writeable


@pytest.mark.parametrize(
    ("switch", "prior", "seed"), [(0.02, 0.5, 0), (0.3, 0.2, 1), (0.6, 0.9, 2)]
)
def test_hmm_posterior_random_ell_matches_path_enumeration(
    switch: float, prior: float, seed: int
) -> None:
    ell = np.random.default_rng(seed).normal(0.0, 2.0, 10)
    got = L.hmm_posterior(ell, switch, prior)
    np.testing.assert_allclose(
        got, _brute_posterior(ell, switch, prior), atol=1e-12
    )


def test_hmm_posterior_single_token_is_bayes_update() -> None:
    post = L.hmm_posterior(np.array([math.log(9.0)]), 0.02, 0.5)
    assert post[0] == pytest.approx(0.9, abs=1e-15)


def test_hmm_posterior_empty_returns_empty() -> None:
    assert L.hmm_posterior(np.empty(0)).shape == (0,)


def test_hmm_posterior_extreme_ell_stays_finite() -> None:
    ell = np.tile([27.6, -8.0], 2000)
    post = L.hmm_posterior(ell)
    assert np.all(np.isfinite(post))
    assert np.all((post >= 0.0) & (post <= 1.0))


@pytest.mark.parametrize(
    ("ell", "kw"),
    [
        (np.array([0.0, np.nan]), {}),
        (np.array([0.0, np.inf]), {}),
        (np.zeros((2, 2)), {}),
        (np.zeros(3), {"switch": 0.0}),
        (np.zeros(3), {"switch": 1.0}),
        (np.zeros(3), {"prior": 1.0}),
    ],
)
def test_hmm_posterior_invalid_input_raises(ell: np.ndarray, kw: dict) -> None:
    with pytest.raises(ValueError):
        L.hmm_posterior(ell, **kw)


def _mask_from(runs: list[tuple[int, int]], n: int) -> np.ndarray:
    post = np.zeros(n)
    for s, e in runs:
        post[s : e + 1] = 0.95
    return post


@pytest.mark.parametrize(
    ("runs", "n", "expected"),
    [
        ([(0, 39)], 40, [(0, 40)]),
        ([(10, 30)], 40, [(16, 25)]),
        ([(0, 10)], 40, [(0, 5)]),
        ([(30, 39)], 40, [(36, 40)]),
        ([(10, 21)], 40, []),
        ([(10, 22)], 40, [(16, 17)]),
        ([(0, 5), (20, 39)], 40, [(26, 40)]),
    ],
)
def test_retained_mask_trims_internal_boundaries_only(
    runs: list[tuple[int, int]], n: int, expected: list[tuple[int, int]]
) -> None:
    mask = L.retained_mask(_mask_from(runs, n), 0.9, 6)
    assert list(L.retained_runs(mask)) == expected


def test_retained_mask_trim_zero_is_threshold_only() -> None:
    post = np.array([0.1, 0.9, 0.95, 0.89, 1.0])
    mask = L.retained_mask(post, 0.9, 0)
    assert mask.tolist() == [False, True, True, False, True]


@pytest.mark.parametrize(
    ("post", "thr", "trim"),
    [
        (np.array([0.5, 1.2]), 0.9, 6),
        (np.array([0.5, np.nan]), 0.9, 6),
        (np.array([0.5]), 0.0, 6),
        (np.array([0.5]), 0.9, -1),
    ],
)
def test_retained_mask_invalid_input_raises(
    post: np.ndarray, thr: float, trim: int
) -> None:
    with pytest.raises(ValueError):
        L.retained_mask(post, thr, trim)


def test_retained_runs_half_open_runs() -> None:
    mask = np.array([1, 1, 0, 0, 1, 0, 1], dtype=bool)
    assert L.retained_runs(mask) == ((0, 2), (4, 5), (6, 7))
    assert L.retained_runs(np.zeros(0, dtype=bool)) == ()
    with pytest.raises(TypeError):
        L.retained_runs(np.array([1, 0]))


def test_slot_llr_hand_values() -> None:
    e = np.array([0.1, 0.5, 50.0, 0.0])
    p_hat = np.array([0.5, 0.1, 0.5, 1.0])
    got = L.slot_llr(e, p_hat, 8.0)
    want = [math.log(2) - 0.1, math.log(10) - 4.5, -8.0, 0.0]
    np.testing.assert_allclose(got, want, rtol=0, atol=1e-12)


def test_slot_llr_text_only_fallback_is_log2_minus_e_floored() -> None:
    e = np.array([0.0, 0.5, 8.0, 9.0])
    got = L.slot_llr(e, None, 8.0)
    want = [math.log(2), math.log(2) - 0.5, math.log(2) - 8.0, -8.0]
    np.testing.assert_allclose(got, want, rtol=0, atol=1e-12)


def test_slot_llr_zero_p_hat_clipped_to_floor() -> None:
    got = L.slot_llr(np.array([1e-13, 1.0]), np.array([0.0, 0.0]), 8.0)
    assert got[0] == pytest.approx(-math.log(1e-12) - (1e12 - 1) * 1e-13)
    assert got[1] == -8.0


@pytest.mark.parametrize(
    ("e", "p_hat", "B"),
    [
        (np.array([-0.1]), None, 8.0),
        (np.array([np.inf]), None, 8.0),
        (np.array([1.0]), np.array([1.5]), 8.0),
        (np.array([1.0]), np.array([0.5, 0.5]), 8.0),
        (np.array([1.0]), None, 0.0),
    ],
)
def test_slot_llr_invalid_input_raises(
    e: np.ndarray, p_hat: np.ndarray | None, B: float
) -> None:
    with pytest.raises(ValueError):
        L.slot_llr(e, p_hat, B)


def test_slot_llr_foreign_low_prob_token_has_negative_mean_e1() -> None:
    e = np.random.default_rng(3).exponential(size=200_000)
    ell = L.slot_llr(e, np.full(e.size, 1e-5), 8.0)
    assert ell.mean() == pytest.approx(_null_mean(1e-5), abs=0.01)
    assert ell.mean() < -7.9
    assert (ell > 0).mean() < 5e-4


@pytest.mark.parametrize("p_hat", [0.5, 0.1, 1e-2, 1e-3, 3.35e-4, 1e-4, 1e-6])
def test_slot_llr_null_negative_owner_positive_means(p_hat: float) -> None:
    rng = np.random.default_rng(4)
    m = rng.exponential(size=100_000)
    null = L.slot_llr(m, np.full(m.size, p_hat), 8.0)
    owner = L.slot_llr(p_hat * m, np.full(m.size, p_hat), 8.0)
    sd = max(float(null.std()), float(owner.std())) / math.sqrt(m.size)
    assert null.mean() == pytest.approx(_null_mean(p_hat), abs=5 * sd + 1e-9)
    assert owner.mean() == pytest.approx(_owner_mean(p_hat), abs=5 * sd + 1e-9)
    assert _null_mean(p_hat) < 0.0 < _owner_mean(p_hat)


def test_private_exponents_match_sampler_race_uniforms() -> None:
    tokens, _, state = _splice(7, n_own=120, n_for=0)
    plan = plan_slots(tokens, KEYS, P)
    private = np.flatnonzero(plan.layer == "P")
    assert [state.layers[t] for t in plan.pos[private]] == ["P"] * private.size
    e = L.private_exponents(tokens, plan, KEYS, P, ADDR, NU)
    code = chunks(codeword(KEYS, ADDR, NU), P.K, P.width)
    assert tuple(int(v) for v in code) == state.private_chunks
    for i, s in enumerate(private):
        ctx = [int(c) for c in plan.ctx[s]]
        j = int(plan.chunk[s])
        u = uniforms(
            ctx_seed(KEYS.K_P_race, "P", ctx),
            eta_chunk(j, int(code[j])),
            tokens[plan.pos[s]],
        )
        assert e[i] == -math.log(float(u))


def test_private_llr_zero_outside_private_slots() -> None:
    tokens, p_hat, _ = _splice(8, n_own=60, n_for=0)
    plan = plan_slots(tokens, KEYS, P)
    ell = L.private_llr(tokens, plan, KEYS, P, ADDR, NU, p_hat)
    private_pos = set(plan.pos[plan.layer == "P"].tolist())
    other = [t for t in range(len(tokens)) if t not in private_pos]
    assert ell.shape == (60,)
    assert np.all(ell[other] == 0.0)
    assert np.all(ell[sorted(private_pos)] != 0.0)


def test_private_llr_reads_only_private_p_hat_entries() -> None:
    tokens, p_hat, _ = _splice(9, n_own=60, n_for=0)
    plan = plan_slots(tokens, KEYS, P)
    noisy = p_hat.copy()
    noisy[np.setdiff1d(np.arange(60), plan.pos[plan.layer == "P"])] = np.nan
    np.testing.assert_array_equal(
        L.private_llr(tokens, plan, KEYS, P, ADDR, NU, noisy),
        L.private_llr(tokens, plan, KEYS, P, ADDR, NU, p_hat),
    )


def test_localize_splice_owner_retained_foreign_rejected() -> None:
    trials = []
    for seed in range(6):
        tokens, p_hat, _ = _splice(seed)
        plan = plan_slots(tokens, KEYS, P)
        ell = L.private_llr(tokens, plan, KEYS, P, ADDR, NU, p_hat)
        loc = L.localize(ell, P)
        is_owner = np.arange(len(tokens)) < 100
        trials.append(L.splice_authority(is_owner, loc.retained))
    summary = L.summarize_splice(trials)
    assert summary.foreign_any == 0.0
    assert summary.owner_retained > 0.75


def test_localize_wrong_nonce_retains_nothing() -> None:
    tokens, p_hat, _ = _splice(0)
    plan = plan_slots(tokens, KEYS, P)
    ell = L.private_llr(tokens, plan, KEYS, P, ADDR, NU ^ 1, p_hat)
    assert not L.localize(ell, P).retained.any()


def test_private_llr_plan_from_other_tokens_raises() -> None:
    tokens, _, _ = _splice(1, n_own=40, n_for=0)
    plan = plan_slots(tokens, KEYS, P)
    shifted = [tokens[0] ^ 1, *tokens[1:]]
    with pytest.raises(ValueError, match="contexts"):
        L.private_llr(shifted, plan, KEYS, P, ADDR, NU)
    with pytest.raises(ValueError, match="positions"):
        L.private_llr(tokens[:10], plan, KEYS, P, ADDR, NU)


@pytest.mark.parametrize(
    ("address", "nonce"), [(-1, 0), (2**32, 0), (0, 256), (0, -1)]
)
def test_private_llr_out_of_range_hypothesis_raises(
    address: int, nonce: int
) -> None:
    tokens = [1, 2, 3, 4, 5]
    plan = plan_slots(tokens, KEYS, P)
    with pytest.raises(ValueError):
        L.private_llr(tokens, plan, KEYS, P, address, nonce)


def test_private_llr_p_hat_wrong_length_raises() -> None:
    tokens = [1, 2, 3, 4, 5]
    plan = plan_slots(tokens, KEYS, P)
    with pytest.raises(ValueError, match="shape"):
        L.private_llr(tokens, plan, KEYS, P, ADDR, NU, np.full(4, 0.5))


def test_private_llr_deterministic_across_calls() -> None:
    tokens, p_hat, _ = _splice(2, n_own=50, n_for=50)
    plan = plan_slots(tokens, KEYS, P)
    a = L.private_llr(tokens, plan, KEYS, P, ADDR, NU, p_hat)
    b = L.private_llr(
        tokens, plan_slots(tokens, KEYS, P), KEYS, P, ADDR, NU, p_hat
    )
    np.testing.assert_array_equal(a, b)


def test_splice_authority_counts_hand_example() -> None:
    owner = np.array([1, 1, 1, 1, 0, 0, 0, 0, 0, 0], dtype=bool)
    trusted = np.array([1, 1, 0, 1, 1, 0, 0, 0, 0, 0], dtype=bool)
    got = L.splice_authority(owner, trusted)
    assert got == L.SpliceAuthority(4, 6, 3, 1)
    assert got.owner_fraction == 0.75
    assert got.foreign_fraction == pytest.approx(1 / 6)


def test_summarize_splice_hand_example() -> None:
    trials = [
        L.SpliceAuthority(4, 6, 3, 1),
        L.SpliceAuthority(8, 2, 8, 0),
        L.SpliceAuthority(0, 5, 0, 0),
    ]
    got = L.summarize_splice(trials)
    assert got.n_trials == 3
    assert got.foreign_mean == pytest.approx((1 / 6 + 0 + 0) / 3)
    assert got.foreign_any == pytest.approx(1 / 3)
    assert got.owner_retained == pytest.approx((0.75 + 1.0) / 2)


def test_summarize_splice_foreign_only_owner_retained_none() -> None:
    got = L.summarize_splice([L.SpliceAuthority(0, 5, 0, 0)])
    assert got.owner_retained is None
    assert got.foreign_mean == 0.0 and got.foreign_any == 0.0


def test_summarize_splice_whole_text_authority_counts_any_foreign() -> None:
    owner = np.arange(170) < 150
    trusted_all = np.ones(170, dtype=bool)
    untrusted = np.zeros(170, dtype=bool)
    trials = [L.splice_authority(owner, trusted_all)] * 199
    trials.append(L.splice_authority(owner, untrusted))
    assert L.summarize_splice(trials).foreign_any == pytest.approx(0.995)


@pytest.mark.parametrize(
    ("owner", "trusted", "err"),
    [
        (np.ones(3, dtype=bool), np.ones(4, dtype=bool), ValueError),
        (np.ones(3, dtype=bool), np.ones(3), TypeError),
        (np.ones((3, 1), dtype=bool), np.ones((3, 1), dtype=bool), ValueError),
    ],
)
def test_splice_authority_invalid_input_raises(
    owner: np.ndarray, trusted: np.ndarray, err: type[Exception]
) -> None:
    with pytest.raises(err):
        L.splice_authority(owner, trusted)


def test_summarize_splice_empty_raises() -> None:
    with pytest.raises(ValueError):
        L.summarize_splice([])
