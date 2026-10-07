from __future__ import annotations

import dataclasses
import hashlib
import math

import numpy as np
import pytest
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
from scipy import stats

from senior_design_ai_safety.ppw import keys as K
from senior_design_ai_safety.ppw import prf
from senior_design_ai_safety.ppw.params import PPWParams, layer_thresholds
from senior_design_ai_safety.ppw.slots import plan_slots

MASTER = bytes(range(32))
M64 = 2**64 - 1


def _mix_int(z: int) -> int:
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & M64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & M64
    return z ^ (z >> 31)


def _word_int(seed: int, eta: int, x: int) -> int:
    k = _mix_int((seed + (eta + 1) * prf.GAMMA) & M64)
    return _mix_int((k + (x + 1) * prf.GAMMA) & M64)


# --- params ---------------------------------------------------------------


def test_params_defaults_match_draft() -> None:
    p = PPWParams()
    assert (p.h, p.K, p.width, p.k_P, p.k_O, p.B) == (2, 3, 16, 8, 4, 8.0)
    assert p.shares == (0.25, 0.25, 0.5)
    assert (p.match_top, p.match_p_cap) == (64, 0.9)
    assert (p.alpha_A, p.alpha_O, p.alpha_FA, p.alpha_conf) == (
        1e-3,
        1e-6,
        1e-9,
        1e-6,
    )
    assert (p.prf, p.epochs_searched, p.nonce_scope) == (
        "splitmix",
        1,
        "message",
    )
    assert p.org_token_chunks * p.org_token_width == 56


def test_params_variants_valid_and_frozen() -> None:
    c4 = dataclasses.replace(PPWParams(), K=4, width=12)
    v60 = PPWParams(shares=(0.20, 0.20, 0.60), k_P=4)
    assert (c4.K, c4.width, v60.k_P) == (4, 12, 4)
    with pytest.raises(dataclasses.FrozenInstanceError):
        c4.K = 3  # type: ignore[misc]


def test_params_list_shares_coerced_to_hashable_tuple() -> None:
    p = PPWParams(shares=[0.25, 0.25, 0.5])  # type: ignore[arg-type]
    assert p.shares == (0.25, 0.25, 0.5) and hash(p) == hash(PPWParams())


@pytest.mark.parametrize(
    "kwargs",
    [
        {"K": 4, "width": 16},
        {"K": 1, "width": 48},
        {"shares": (0.3, 0.3, 0.3)},
        {"shares": (0.25, 0.25, 0.5000001)},
        {"shares": (0.5, 0.5)},
        {"shares": (-0.5, 0.5, 1.0)},
        {"prf": "chacha"},
        {"nonce_scope": "turn"},
        {"k_P": 17},
        {"k_O": -1},
        {"h": 0},
        {"B": float("nan")},
        {"B": 0.0},
        {"match_p_cap": 1.0},
        {"alpha_FA": 0.0},
        {"epochs_searched": 0},
        {"scan_ratio": 1.0},
        {"max_prob_cap": 0.0},
        {"entropy_floor": -0.1},
        {"org_token_chunks": 3},
    ],
)
def test_params_invalid_raises(kwargs: dict) -> None:
    with pytest.raises(ValueError):
        PPWParams(**kwargs)


@pytest.mark.parametrize("kwargs", [{"h": True}, {"K": 3.0}, {"B": "8"}])
def test_params_wrong_type_raises(kwargs: dict) -> None:
    with pytest.raises(TypeError):
        PPWParams(**kwargs)


def test_layer_thresholds_exact_rationals() -> None:
    assert PPWParams().layer_thresholds == (2**62, 2**63)
    t = PPWParams(shares=(0.2, 0.2, 0.6)).layer_thresholds
    assert t == (2**64 // 5, 2 * 2**64 // 5)
    assert layer_thresholds((1, 0, 0)) == (2**64, 2**64)
    assert layer_thresholds((0, 0, 1)) == (0, 0)


# --- keys -----------------------------------------------------------------


def test_kdf_regression_vector_k_a() -> None:
    k_a = K.kdf(MASTER, b"A").hex()
    assert k_a.startswith("8eb537d7") and k_a.endswith("1544aa05")


def test_kdf_byte_encoding_matches_spec() -> None:
    label, info = b"member", (7).to_bytes(8, "little") + b"\x02\0\0\0"
    data = b"\x06\x00" + label + b"\x0c\x00" + info
    want = hashlib.blake2b(
        data, key=MASTER, digest_size=32, person=b"ppw1.kdf"
    ).digest()
    assert K.kdf(MASTER, label, info) == want
    assert K.org_member_key(MASTER, 7, 2) == want


def test_kdf_length_prefix_separates_fields() -> None:
    assert K.kdf(MASTER, b"ab", b"c") != K.kdf(MASTER, b"a", b"bc")


@pytest.mark.parametrize(
    ("key", "label"), [(bytes(16), b"A"), (bytes(64), b"A"), (MASTER, "A")]
)
def test_kdf_bad_inputs_raise(key: bytes, label: object) -> None:
    with pytest.raises((ValueError, TypeError)):
        K.kdf(key, label)  # type: ignore[arg-type]


def test_derive_keyring_labels_and_layer_key() -> None:
    k_a = K.kdf(MASTER, b"A")
    ring = K.derive_keyring(k_a, MASTER)
    assert ring.K_L == K.kdf(k_a, b"layer")
    assert ring.K_P_race == K.kdf(MASTER, b"P-race")
    assert ring.K_P_chunk == K.kdf(MASTER, b"P-chunk")
    assert ring.K_R == K.kdf(MASTER, b"P-perm")
    assert ring.K_O is None and ring.org_mode is None
    assert len({ring.K_P_race, ring.K_P_chunk, ring.K_P_base, ring.K_R}) == 4
    assert k_a.hex() not in repr(ring) and MASTER.hex() not in repr(ring)


def test_keyring_org_key_without_mode_raises() -> None:
    ring = K.derive_keyring(K.kdf(MASTER, b"A"), MASTER)
    with pytest.raises(ValueError):
        dataclasses.replace(ring, K_O=bytes(32))


def test_keyset_roles_share_org_r_and_differ_from_x() -> None:
    rec = K.keyset_keyring(MASTER, 3, K.Role.RECIPIENT)
    col = K.keyset_keyring(MASTER, 3, K.Role.COLLEAGUE)
    ext = K.keyset_keyring(MASTER, 3, K.Role.EXTERNAL)
    assert rec.K_A == col.K_A == ext.K_A
    assert rec.K_O == col.K_O != ext.K_O
    assert len({rec.K_P_race, col.K_P_race, ext.K_P_race}) == 3
    root_r = K.keyset_org_root(MASTER, 3, "R")
    assert rec.K_O == K.org_epoch_key(root_r, 0)
    assert rec == K.keyset_keyring(MASTER, 3, "recipient")


def test_keyset_indices_give_independent_general_keys() -> None:
    k_as = {K.keyset_general_key(MASTER, i) for i in range(20)}
    assert len(k_as) == 20
    assert K.keyset_general_key(MASTER, 0) != K.kdf(MASTER, b"A")


def test_keyset_org_modes_select_org_key() -> None:
    root_x = K.keyset_org_root(MASTER, 0, "X")
    mem = K.keyset_keyring(
        MASTER, 0, K.Role.EXTERNAL, K.OrgMode.MEMBER, epoch=2, member=5
    )
    tok = K.keyset_keyring(MASTER, 0, K.Role.EXTERNAL, K.OrgMode.TOKEN, 2)
    assert mem.K_O == K.org_member_key(root_x, 5, 2)
    assert tok.K_O == K.org_carrier_key(root_x, 2)
    assert tok.org_mode is K.OrgMode.TOKEN
    assert K.org_oprf_seed(root_x, 2) not in {mem.K_O, tok.K_O}
    with pytest.raises(ValueError):
        K.keyset_keyring(MASTER, 0, K.Role.EXTERNAL, K.OrgMode.MEMBER)
    with pytest.raises(ValueError):
        K.keyset_keyring(MASTER, 0, K.Role.EXTERNAL, member=1)
    with pytest.raises(ValueError):
        K.keyset_org_root(MASTER, 0, "Q")


# --- prf ------------------------------------------------------------------


def test_splitmix_stream_seed0_matches_reference() -> None:
    z = prf.mix64([(i * prf.GAMMA) & M64 for i in (1, 2, 3)])
    want = [0xE220A8397B1DCDAF, 0x6E789E6AA1B965F4, 0x06C45D188009454F]
    assert z.tolist() == want


def test_mix64_fixed_points() -> None:
    assert prf.mix64([0, 1]).tolist() == [0, 0x5692161D100B05E5]


def test_mix64_matches_pure_int_on_random_words() -> None:
    z = np.random.default_rng(4).integers(0, 2**64, 10_000, dtype=np.uint64)
    want = [_mix_int(int(v)) for v in z]
    assert prf.mix64(z).tolist() == want


def test_mix64_does_not_mutate_input() -> None:
    z = np.arange(5, dtype=np.uint64)
    prf.mix64(z)
    assert z.tolist() == [0, 1, 2, 3, 4]


def test_unit_endpoints_exact() -> None:
    u = prf.unit(np.array([0, M64, 2**63], dtype=np.uint64))
    assert u.tolist() == [2.0**-53, 1 - 2.0**-53, 0.5 + 2.0**-53]
    assert 1.0 - u[1] == 2.0**-53
    assert np.isfinite(np.log(u)).all() and np.isfinite(np.log1p(-u)).all()


def test_ctx_seed_regression_and_byte_encoding() -> None:
    k_a = K.kdf(MASTER, b"A")
    msg = b"A\x02" + (1000).to_bytes(4, "little") + (2000).to_bytes(4, "little")
    raw = hashlib.blake2b(
        msg, key=k_a, digest_size=8, person=b"ppw1.ctx"
    ).digest()
    seed = prf.ctx_seed(k_a, "A", (1000, 2000))
    assert seed == 0x97650485965DECF5 == int.from_bytes(raw, "little")
    assert prf.ctx_seed(k_a, "A", np.array([1000, 2000])) == seed


def test_ctx_seed_code_and_length_separate() -> None:
    k = K.kdf(MASTER, b"A")
    seeds = {prf.ctx_seed(k, c, (5, 6)) for c in "AOPLC"}
    assert len(seeds) == 5
    assert prf.ctx_seed(k, "A", (5,)) != prf.ctx_seed(k, "A", (5, 0))


@pytest.mark.parametrize(
    ("code", "ctx", "key"),
    [
        ("Z", (1, 2), MASTER),
        ("A", (1, 2**32), MASTER),
        ("A", (-1, 2), MASTER),
        ("A", (1, 2), MASTER[:31]),
    ],
)
def test_ctx_seed_invalid_raises(code: str, ctx: tuple, key: bytes) -> None:
    with pytest.raises(ValueError):
        prf.ctx_seed(key, code, ctx)


def test_uniforms_regression_vector() -> None:
    u = prf.uniforms(0x97650485965DECF5, 0, [0, 1, 2, 151935])
    want = [
        0.1032412997639568,
        0.976144292659647,
        0.9545054281000104,
        0.7355218796059891,
    ]
    assert u.tolist() == want


@pytest.mark.parametrize(
    ("seed", "eta", "x"),
    [(0, 0, 0), (M64, M64, 2**32 - 1), (123, (2 << 32) | 0xBEEF, 77)],
)
def test_words_equal_two_level_splitmix(seed: int, eta: int, x: int) -> None:
    assert int(prf.words(seed, eta, x)) == _word_int(seed, eta, x)


def test_uniforms_grid_shape_rows_match_scalar_hyp() -> None:
    u = prf.uniforms(99, np.arange(5), np.arange(7))
    assert u.shape == (5, 7)
    for i in range(5):
        assert np.array_equal(u[i], prf.uniforms(99, i, np.arange(7)))
    assert prf.uniforms(99, 3, 4).shape == ()


@pytest.mark.parametrize(
    "tokens", [[2**32], np.array([-1]), np.array([1.0]), [True]]
)
def test_uniforms_invalid_tokens_raise(tokens: object) -> None:
    with pytest.raises((ValueError, TypeError)):
        prf.uniforms(1, 0, tokens)


def test_as_uint64_accepts_full_range_rejects_negative() -> None:
    assert prf.as_uint64(M64, "z").tolist() == M64
    assert prf.as_uint64([M64, 0], "z").dtype == np.uint64
    with pytest.raises((ValueError, OverflowError)):
        prf.as_uint64([-1, M64], "z")
    with pytest.raises((ValueError, OverflowError)):
        prf.as_uint64(2**64, "z")


def test_prf_1_lists_of_numpy_integer_scalars_accepted() -> None:
    toks = list(np.arange(5) + 5)
    assert prf.as_uint64([np.uint64(M64)], "z").tolist() == [M64]
    np.testing.assert_array_equal(
        prf.uniforms(1, [np.uint64(3)], toks),
        prf.uniforms(1, [3], np.arange(5) + 5),
    )
    keys = K.derive_keyring(K.kdf(MASTER, b"A"), MASTER)
    got = plan_slots(toks, keys, PPWParams())
    ref = plan_slots(np.arange(5) + 5, keys, PPWParams())
    assert got.pos.tolist() == ref.pos.tolist() == [2, 3, 4]
    for f in ("ctx", "layer", "chunk"):
        np.testing.assert_array_equal(getattr(got, f), getattr(ref, f))
    for bad in ([np.True_], [np.float64(3.0)]):
        with pytest.raises(TypeError):
            prf.as_uint64(bad, "z")
    with pytest.raises(ValueError):
        prf.as_uint64([np.int64(-1)], "z")


def test_uniforms_null_law_uniform_and_exp() -> None:
    u = prf.uniforms(2024, np.arange(500), np.arange(100)).ravel()
    assert stats.kstest(u, "uniform").statistic < 0.012
    y = -np.log1p(-u)
    assert abs(y.mean() - 1.0) < 4.0 / math.sqrt(y.size)


def test_words_aes_matches_single_block_encryption() -> None:
    seed16 = prf.ctx_seed16(K.kdf(MASTER, b"A"), "P", (3, 4))
    hyps = np.array([0, (1 << 32) | 9, M64], dtype=np.uint64)
    toks = np.array([0, 5, 2**32 - 1], dtype=np.uint64)
    got = prf.words_aes(seed16, hyps, toks)
    for i, e in enumerate(hyps.tolist()):
        for j, x in enumerate(toks.tolist()):
            enc = Cipher(algorithms.AES(seed16), modes.ECB()).encryptor()
            block = int(e).to_bytes(8, "little") + int(x).to_bytes(8, "little")
            ct = enc.update(block) + enc.finalize()
            assert int(got[i, j]) == int.from_bytes(ct[:8], "little")


def test_ctx_seed16_byte_encoding() -> None:
    k = K.kdf(MASTER, b"A")
    msg = b"P\x02" + (3).to_bytes(4, "little") + (4).to_bytes(4, "little")
    want = hashlib.blake2b(
        msg, key=k, digest_size=16, person=b"ppw1.ctxaes"
    ).digest()
    assert prf.ctx_seed16(k, "P", (3, 4)) == want


def test_uniforms_aes_null_law_uniform() -> None:
    seed16 = prf.ctx_seed16(K.kdf(MASTER, b"A"), "A", (1, 2))
    u = prf.uniforms_aes(seed16, np.arange(200), np.arange(250)).ravel()
    assert stats.kstest(u, "uniform").statistic < 0.012
    assert u.min() > 0.0 and u.max() < 1.0


def test_slot_uniforms_dispatches_on_prf() -> None:
    k, ctx, hyps, toks = MASTER, (8, 9), np.arange(3), np.arange(4)
    sm = prf.slot_uniforms(k, "O", ctx, hyps, toks)
    aes = prf.slot_uniforms(k, "O", ctx, hyps, toks, prf="aes")
    assert np.array_equal(
        sm, prf.uniforms(prf.ctx_seed(k, "O", ctx), hyps, toks)
    )
    assert np.array_equal(
        aes, prf.uniforms_aes(prf.ctx_seed16(k, "O", ctx), hyps, toks)
    )
    assert not np.array_equal(sm, aes)
    with pytest.raises(ValueError):
        prf.slot_uniforms(k, "O", ctx, hyps, toks, prf="xor")


def test_uniforms_deterministic_across_calls() -> None:
    a = prf.slot_uniforms(MASTER, "P", (1, 2), np.arange(2**16), [5, 9])
    b = prf.slot_uniforms(MASTER, "P", (1, 2), np.arange(2**16), [5, 9])
    assert a.shape == (2**16, 2) and np.array_equal(a, b)
