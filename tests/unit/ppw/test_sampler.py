from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest
from scipy import stats

from senior_design_ai_safety.ppw import keys as K
from senior_design_ai_safety.ppw import sampler as S
from senior_design_ai_safety.ppw.codeword import chunks, codeword
from senior_design_ai_safety.ppw.params import PPWParams
from senior_design_ai_safety.ppw.prf import ctx_seed, slot_uniforms, uniforms
from senior_design_ai_safety.ppw.slots import chunk_of, eta_chunk, plan_slots

MASTER = bytes(range(32))
P = PPWParams()
KEYS = K.keyset_keyring(MASTER, 0, K.Role.RECIPIENT)
ADDR, NU_P, NU_O = 0x9A3F21C7, 0x5D, 3
PAYLOAD = 0xABCDEF12345678


def _state(
    params: PPWParams = P, keys: K.KeyRing = KEYS, **kw
) -> S.SamplerState:
    kw.setdefault("nu_P", NU_P)
    kw.setdefault("nu_O", NU_O)
    return S.start_message(keys, params, ADDR, np.random.default_rng(11), **kw)


def _run(
    state: S.SamplerState,
    steps: int = 300,
    vocab: int = 40,
    scramble: bool = False,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    rng = np.random.default_rng(5)
    ps, ids = [], []
    for _ in range(steps):
        p = rng.dirichlet(np.full(vocab, 0.5))
        x = rng.choice(2**31, vocab, replace=False) if scramble else None
        S.sample_step(p, state, x)
        ps.append(p)
        ids.append(np.arange(vocab) if x is None else x)
    return ps, ids


def _race_key_eta(state: S.SamplerState, layer: str, ctx: tuple) -> tuple:
    keys, p = state.keys, state.params
    if layer == "A":
        return keys.K_A, 0
    if layer == "O":
        if keys.org_mode is K.OrgMode.TOKEN:
            j = chunk_of(keys.K_O, ctx, 4)
            return keys.K_O, eta_chunk(j, (PAYLOAD >> (14 * j)) & 0x3FFF)
        return keys.K_O, state.nu_O
    c = chunks(codeword(keys, ADDR, state.nu_P), p.K, p.width)
    j = chunk_of(keys.K_P_chunk, ctx, p.K)
    return keys.K_P_race, eta_chunk(j, int(c[j]))


def _verified(state: S.SamplerState, ps: list, ids: list) -> int:
    plan = plan_slots(state.tokens, state.keys, state.params)
    n = 0
    for t, layer, ctx in zip(plan.pos, plan.layer, plan.ctx, strict=True):
        assert state.layers[t] == layer
        key, eta = _race_key_eta(state, str(layer), tuple(ctx.tolist()))
        u = slot_uniforms(
            key, str(layer), tuple(ctx.tolist()), eta, ids[t], state.params.prf
        )
        assert ids[t][S.race_argmax(ps[t], u, ids[t])] == state.tokens[t]
        n += 1
    embedded = {t for t, ell in enumerate(state.layers) if ell}
    assert embedded == set(plan.pos.tolist())
    return n


# --- race -----------------------------------------------------------------


def test_race_argmax_weather_example() -> None:
    p, u = np.array([0.4, 0.3, 0.2, 0.1]), np.array([0.3, 0.9, 0.7, 0.2])
    assert S.race_argmax(p, u) == 1
    assert np.allclose(
        u ** (1 / p), [0.0493, 0.7038, 0.1681, 1.024e-7], rtol=2e-3
    )


def test_race_argmax_gumbel_equals_ratio_form() -> None:
    rng = np.random.default_rng(8)
    for _ in range(1000):
        p = rng.dirichlet(np.full(50, 0.3))
        u = rng.random(50)
        u[u == 0.0] = 0.5
        assert S.race_argmax(p, u) == int(np.argmax(np.log(u) / p))


def test_race_argmax_zero_prob_never_wins() -> None:
    p = np.array([0.0, 0.5, 0.5])
    u = np.array([1 - 2.0**-53, 0.5, 0.5])
    assert S.race_argmax(p, u) == 1
    assert S.race_argmax(p, u, ids=[9, 7, 3]) == 2


@pytest.mark.parametrize(
    ("p", "u"),
    [
        ([0.5, 0.5], [0.5, 1.0]),
        ([0.5, 0.5], [0.0, 0.5]),
        ([0.5, 0.5], [0.5]),
        ([-0.1, 1.1], [0.5, 0.5]),
        ([0.0, 0.0], [0.5, 0.5]),
        ([np.nan, 1.0], [0.5, 0.5]),
    ],
)
def test_race_argmax_invalid_inputs_raise(p: list, u: list) -> None:
    with pytest.raises(ValueError):
        S.race_argmax(np.array(p), np.array(u))


def test_race_argmax_float32_uniforms_raise() -> None:
    with pytest.raises(TypeError):
        S.race_argmax([0.5, 0.5], np.array([0.2, 0.3], dtype=np.float32))


@pytest.fixture(scope="module")
def mc_race() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = 40_000
    p = np.array([0.4, 0.3, 0.2, 0.1])
    seed = ctx_seed(KEYS.K_A, "A", (1, 2))
    u = uniforms(seed, np.arange(n), np.arange(4))
    win = np.array([S.race_argmax(p, row) for row in u])
    return p, u, win


def test_race_winner_frequencies_unbiased(mc_race: tuple) -> None:
    p, _, win = mc_race
    freq = np.bincount(win, minlength=4) / win.size
    sigma = np.sqrt(p * (1 - p) / win.size)
    assert np.all(np.abs(freq - p) < 4 * sigma)


def test_race_winner_h1_law(mc_race: tuple) -> None:
    p, u, win = mc_race
    e = -np.log(u[np.arange(win.size), win])
    for y in range(4):
        ey = e[win == y]
        assert abs(ey.mean() - p[y]) < 4 * p[y] / math.sqrt(ey.size)
    v = u[np.arange(win.size), win] ** (1.0 / p[win])
    assert stats.kstest(v, "uniform").statistic < 0.0135


def test_embedding_allowed_entropy_floor_and_cap() -> None:
    p = PPWParams(entropy_floor=0.5, max_prob_cap=0.9)
    assert S.embedding_allowed(0.6, 0.5, p)
    assert not S.embedding_allowed(0.4, 0.5, p)
    assert not S.embedding_allowed(0.6, 0.9, p)
    assert S.embedding_allowed(0.0, 1.0, P)


# --- sampler state and steps ----------------------------------------------


def test_sample_step_verifier_reproduces_every_slot() -> None:
    state = _state()
    ps, ids = _run(state)
    assert _verified(state, ps, ids) > 100
    assert {"A", "O", "P"} <= set(state.layers)
    assert state.layers[:2] == ["", ""]


def test_sample_step_wrong_nonce_breaks_private_races() -> None:
    state = _state()
    ps, ids = _run(state)
    wrong = dataclasses.replace(state, nu_P=NU_P ^ 1)
    with pytest.raises(AssertionError):
        _verified(wrong, ps, ids)


def test_sample_step_scrambled_ids_replay() -> None:
    state = _state()
    ps, ids = _run(state, steps=120, scramble=True)
    assert all(
        tok in set(x.tolist()) for tok, x in zip(state.tokens, ids, strict=True)
    )
    assert _verified(state, ps, ids) > 50


def test_sample_step_aes_prf_reproduced() -> None:
    state = _state(PPWParams(prf="aes"))
    ps, ids = _run(state, steps=120)
    assert _verified(state, ps, ids) > 50


def test_sample_step_org_token_mode_reproduced() -> None:
    keys = K.keyset_keyring(MASTER, 0, K.Role.RECIPIENT, K.OrgMode.TOKEN)
    state = _state(keys=keys, org_payload=PAYLOAD)
    ps, ids = _run(state, steps=200)
    assert _verified(state, ps, ids) > 50 and "O" in state.layers


def test_sample_step_without_org_key_plain_samples_o_slots() -> None:
    keys = K.derive_keyring(K.kdf(MASTER, b"A"), MASTER)
    state = _state(keys=keys)
    _run(state, steps=200)
    plan = plan_slots(state.tokens, keys, P)
    o_pos = plan.pos[plan.layer == "O"]
    assert o_pos.size > 0 and all(state.layers[t] == "" for t in o_pos)
    assert "P" in state.layers


def test_sample_step_deterministic_given_seeds() -> None:
    a, b = _state(), _state()
    _run(a, steps=150)
    _run(b, steps=150)
    assert a.tokens == b.tokens and a.layers == b.layers


def test_entropy_floor_skips_embedding_but_marks_seen() -> None:
    state = _state(PPWParams(entropy_floor=100.0))
    _run(state, steps=200)
    assert not any(state.layers)
    seen: set[tuple[int, ...]] = set()
    plan_slots(state.tokens, KEYS, P, seen)
    assert seen == state.seen


def test_max_prob_cap_skips_peaked_steps() -> None:
    state = _state(PPWParams(max_prob_cap=0.9))
    peaked = np.full(20, 0.05 / 19)
    peaked[3] = 0.95
    flat = np.full(20, 0.05)
    for t in range(60):
        S.sample_step(peaked if t % 2 else flat, state)
    assert all(state.layers[t] == "" for t in range(1, 60, 2))


def test_special_id_in_context_forces_plain() -> None:
    state = _state(special_ids=frozenset({0}))
    p = np.zeros(5)
    p[0] = 1.0
    for _ in range(3):
        S.sample_step(p, state)
    plan = S.begin_step(state)
    assert state.tokens == [0, 0, 0] and not plan.embeds


def test_begin_step_eta_per_layer() -> None:
    state = _state()
    state.tokens += [10, 11]
    plan = S.begin_step(state)
    ctx = (10, 11)
    key, eta = _race_key_eta(state, plan.layer, ctx)
    assert plan.t == 2 and plan.eta == eta
    assert plan.seed == ctx_seed(key, plan.layer, ctx)
    assert S.begin_step(dataclasses.replace(state, seen={ctx})).layer == ""


def test_session_scope_shares_nonce_and_seen() -> None:
    p = PPWParams(nonce_scope="session")
    session = S.new_session(p, nu_P=7, nu_O=5)
    a = S.start_message(
        KEYS, p, ADDR, np.random.default_rng(1), session=session
    )
    b = S.start_message(
        KEYS, p, ADDR, np.random.default_rng(2), session=session
    )
    assert a.nu_P == b.nu_P == 7 and a.seen is b.seen is session.seen
    assert a.nu_O == b.nu_O == 5
    _run(a, steps=50)
    assert len(session.seen) > 0 and b.seen == session.seen


def test_f1_session_carries_one_org_nonce_for_every_message() -> None:
    p = PPWParams(nonce_scope="session")
    session = S.new_session(p, nu_P=7, nu_O=5)
    states = [
        S.start_message(
            KEYS, p, ADDR, np.random.default_rng(i), session=session
        )
        for i in range(3)
    ]
    assert {(s.nu_P, s.nu_O) for s in states} == {(7, 5)}
    with pytest.raises(ValueError, match="no nonces"):
        S.start_message(
            KEYS, p, ADDR, np.random.default_rng(0), nu_O=5, session=session
        )
    with pytest.raises(ValueError, match="nu_O"):
        S.new_session(p, nu_P=7, nu_O=16)
    assert 0 <= S.new_session(p).nu_O < 16


@pytest.mark.parametrize(
    ("params", "kw"),
    [
        (PPWParams(nonce_scope="session"), {}),
        (PPWParams(nonce_scope="session"), {"nu_P": 1, "session": "s"}),
        (P, {"session": "s"}),
    ],
)
def test_start_message_scope_misuse_raises(params: PPWParams, kw: dict) -> None:
    if kw.get("session") == "s":
        kw["session"] = S.new_session(params, 0)
    with pytest.raises(ValueError):
        S.start_message(KEYS, params, ADDR, np.random.default_rng(0), **kw)


def test_start_message_draws_nonces_in_range() -> None:
    state = S.start_message(KEYS, P, ADDR, np.random.default_rng(0))
    assert 0 <= state.nu_P < 256 and 0 <= state.nu_O < 16


@pytest.mark.parametrize(
    "kw",
    [
        {"nu_P": 256},
        {"nu_O": 16},
        {"nu_P": -1},
        {"org_payload": PAYLOAD},
    ],
)
def test_sampler_state_invalid_values_raise(kw: dict) -> None:
    with pytest.raises(ValueError):
        _state(**kw)


def test_sampler_state_token_mode_requires_payload() -> None:
    keys = K.keyset_keyring(MASTER, 0, K.Role.RECIPIENT, K.OrgMode.TOKEN)
    with pytest.raises(ValueError):
        _state(keys=keys)
    with pytest.raises(ValueError):
        _state(keys=keys, org_payload=2**56)


def test_sampler_state_bad_address_or_rng_raise() -> None:
    with pytest.raises(ValueError):
        S.start_message(KEYS, P, 2**32, np.random.default_rng(0))
    with pytest.raises(TypeError):
        S.start_message(KEYS, P, ADDR, np.random.RandomState(0))  # type: ignore[arg-type]


def test_sampler_private_chunks_match_codeword() -> None:
    state = _state()
    want = chunks(codeword(KEYS, ADDR, NU_P), 3, 16).tolist()
    assert list(state.private_chunks) == want


def test_finish_step_rejects_stale_or_invalid() -> None:
    state = _state()
    plan = S.begin_step(state)
    with pytest.raises(ValueError):
        S.finish_step(state, 1, plan, embedded=True)
    S.finish_step(state, 1, plan, embedded=False)
    with pytest.raises(ValueError):
        S.finish_step(state, 2, plan, embedded=False)


@pytest.mark.parametrize(
    "p", [np.full(4, 0.2), np.array([[0.5, 0.5]]), np.array([])]
)
def test_sample_step_bad_distribution_raises(p: np.ndarray) -> None:
    with pytest.raises(ValueError):
        S.sample_step(p, _state())


def test_sample_step_ids_shape_mismatch_raises() -> None:
    with pytest.raises(ValueError):
        S.sample_step(np.full(4, 0.25), _state(), ids=[1, 2, 3])
