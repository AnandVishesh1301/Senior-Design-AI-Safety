from __future__ import annotations

import hashlib

import numpy as np
import pytest

from senior_design_ai_safety.ppw import codeword as cw
from senior_design_ai_safety.ppw.keys import derive_keyring, kdf
from senior_design_ai_safety.ppw.params import PPWParams

MASTER = bytes(range(32))
KEYS = derive_keyring(kdf(MASTER, b"A"), MASTER)


@pytest.fixture(scope="module")
def tabs() -> np.ndarray:
    return cw.feistel_tables(KEYS.K_R)


@pytest.fixture(scope="module")
def index() -> tuple[cw.RecordIndex, np.ndarray]:
    return cw.build_synthetic_index(KEYS, PPWParams(), 3000)


def _f_direct(i: int, r: int) -> int:
    d = hashlib.blake2b(
        bytes((i,)) + r.to_bytes(2, "little"),
        key=KEYS.K_R,
        digest_size=2,
        person=b"ppw1.feistel",
    ).digest()
    return int.from_bytes(d, "little")


def _pi_direct(x: int) -> int:
    left, right = x >> 16, x & 0xFFFF
    for i in range(10):
        left, right = right, left ^ _f_direct(i, right)
    return (left << 16) | right


def test_feistel_tables_match_round_function(tabs: np.ndarray) -> None:
    assert tabs.shape == (10, 65536) and tabs.dtype == np.uint16
    for i, r in [(0, 0), (3, 4182), (9, 65535)]:
        assert int(tabs[i, r]) == _f_direct(i, r)
    assert not tabs.flags.writeable


def test_permute_regression_vector(tabs: np.ndarray) -> None:
    assert int(cw.permute(tabs, 4182)) == 0xD410E593 == _pi_direct(4182)


def test_permute_matches_direct_feistel(tabs: np.ndarray) -> None:
    xs = [0, 1, 2**16, 2**32 - 1, 0x9A3F21C7]
    got = cw.permute(tabs, np.array(xs, dtype=np.uint64))
    assert got.tolist() == [_pi_direct(x) for x in xs]


def test_unpermute_inverts_and_is_bijective(tabs: np.ndarray) -> None:
    rng = np.random.default_rng(21)
    x = rng.choice(2**32, size=50_000, replace=False).astype(np.uint64)
    x[:2] = [0, 2**32 - 1]
    y = cw.permute(tabs, x)
    assert y.dtype == np.uint32
    assert np.unique(y).size == x.size
    assert np.array_equal(cw.unpermute(tabs, y), x.astype(np.uint32))


def test_permute_rejects_wide_input(tabs: np.ndarray) -> None:
    with pytest.raises(ValueError):
        cw.permute(tabs, [2**32])


def test_codeword_regression_vector() -> None:
    base = cw.base48(KEYS.K_P_base, 0x9A3F21C7)
    mask = cw.mask48(KEYS.K_P_mask, 0x5D)
    assert int(base ^ mask) == 0xF9CB8474BEC0
    assert int(cw.codeword(KEYS, 0x9A3F21C7, 0x5D)) == 0xF9CB8474BEC0


def test_base_mask_byte_encodings() -> None:
    def b48(key: bytes, data: bytes, person: bytes) -> int:
        d = hashlib.blake2b(data, key=key, digest_size=6, person=person)
        return int.from_bytes(d.digest(), "little")

    a, nu = 0xDEADBEEF, 0x1234
    assert int(cw.base48(KEYS.K_P_base, a)) == b48(
        KEYS.K_P_base, a.to_bytes(4, "little"), b"ppw1.base"
    )
    assert int(cw.mask48(KEYS.K_P_mask, nu)) == b48(
        KEYS.K_P_mask, nu.to_bytes(2, "little"), b"ppw1.mask"
    )
    w = cw.base48(KEYS.K_P_base, np.arange(100))
    assert w.shape == (100,) and int(w.max()) < 2**48
    with pytest.raises(ValueError):
        cw.mask48(KEYS.K_P_mask, 2**16)


def test_codeword_xor_invariant_to_nonce() -> None:
    a, a2 = 0x9A3F21C7, 0x0BADF00D
    nus = np.arange(256)
    diff = cw.codeword(KEYS, a, nus) ^ cw.codeword(KEYS, a2, nus)
    base_diff = cw.base48(KEYS.K_P_base, a) ^ cw.base48(KEYS.K_P_base, a2)
    assert np.all(diff == base_diff)


def test_chunks_spec_golden() -> None:
    c = 0xF9CB8474BEC0
    assert cw.chunks(c, 3, 16).tolist() == [0xBEC0, 0x8474, 0xF9CB]
    assert cw.chunks(c, 4, 12).tolist() == [0xEC0, 0x74B, 0xB84, 0xF9C]


def test_chunks_reassemble_codeword() -> None:
    c = np.random.default_rng(2).integers(0, 2**48, 1000, dtype=np.uint64)
    for k, w in [(3, 16), (4, 12)]:
        ch = cw.chunks(c, k, w)
        assert ch.shape == (1000, k)
        back = sum(
            ch[:, j].astype(np.uint64) << np.uint64(w * j) for j in range(k)
        )
        assert np.array_equal(back, c)
    with pytest.raises(ValueError):
        cw.chunks(2**48, 3, 16)


def test_synthetic_index_addresses_are_permuted_ids(
    tabs: np.ndarray, index: tuple[cw.RecordIndex, np.ndarray]
) -> None:
    idx, used_tabs = index
    assert np.array_equal(used_tabs, tabs)
    assert np.array_equal(idx.addresses, cw.permute(tabs, np.arange(3000)))
    assert idx.addresses.dtype == np.uint32 and idx.width == 16
    assert not idx.addresses.flags.writeable


def test_index_chunk_tables_and_inverted_lists(
    index: tuple[cw.RecordIndex, np.ndarray],
) -> None:
    idx, _ = index
    p = PPWParams()
    assert np.array_equal(
        idx.base_chunks,
        cw.chunks(cw.base48(KEYS.K_P_base, idx.addresses), 3, 16),
    )
    assert idx.mask_chunks.shape == (2**p.k_P, 3)
    assert np.array_equal(
        idx.mask_words, cw.mask48(KEYS.K_P_mask, np.arange(256))
    )
    for j in range(3):
        rows = np.concatenate(list(idx.by_chunk[j].values()))
        assert np.array_equal(np.sort(rows), np.arange(3000))
        for v, r in idx.by_chunk[j].items():
            assert np.all(idx.base_chunks[r, j] == v)
    missing = next(v for v in range(2**16) if v not in idx.by_chunk[0])
    assert idx.rows(0, missing).size == 0


def test_index_finds_hypotheses_sharing_a_chunk(
    index: tuple[cw.RecordIndex, np.ndarray],
) -> None:
    idx, _ = index
    c = idx.codewords(17, 5)
    cj = cw.chunks(c, 3, 16)
    for j in range(3):
        for nu2 in (0, 5, 200):
            want = np.flatnonzero(
                cw.chunks(idx.codewords(np.arange(3000), nu2), 3, 16)[:, j]
                == cj[j]
            )
            got = idx.rows(j, int(cj[j]) ^ int(idx.mask_chunks[nu2, j]))
            assert np.array_equal(np.sort(got), want)


def test_index_codewords_match_codeword(
    index: tuple[cw.RecordIndex, np.ndarray],
) -> None:
    idx, _ = index
    rows = np.array([0, 9, 2999])
    want = cw.codeword(KEYS, idx.addresses[rows], 77)
    assert np.array_equal(idx.codewords(rows, 77), want)


def test_index_4x12_variant_shapes() -> None:
    p = PPWParams(K=4, width=12, k_P=4)
    idx = cw.build_index(np.arange(500) * 7919, KEYS, p)
    assert idx.base_chunks.shape == (500, 4) and idx.mask_chunks.shape == (
        16,
        4,
    )
    assert len(idx.by_chunk) == 4 and int(idx.base_chunks.max()) < 2**12


@pytest.mark.parametrize(
    "addresses", [np.array([1, 2, 1]), np.array([], dtype=np.uint64), [2**32]]
)
def test_build_index_invalid_addresses_raise(addresses: object) -> None:
    with pytest.raises(ValueError):
        cw.build_index(addresses, KEYS, PPWParams())
