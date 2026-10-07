"""PPW record addresses and codewords (§3.7-3.8).

`pi_KR` is a 10-round balanced Feistel network on 32-bit addresses with
BLAKE2b round functions; the private codeword is
`c(a, nu) = base48(a) XOR mask48(nu)`, split into `K` little-end chunks of
`width` bits. `RecordIndex` holds an owner DB's base and mask chunks; the
per-chunk inverted lists over base chunk values, which serve every nonce
(§3.8), are `decode_private.DecodeIndex`.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np

from senior_design_ai_safety.ppw.keys import KeyRing, check_key
from senior_design_ai_safety.ppw.params import (
    ADDRESS_BITS,
    CODEWORD_BITS,
    PPWParams,
)
from senior_design_ai_safety.ppw.prf import as_uint64

FEISTEL_ROUNDS = 10
_HALF = 16
_HALF_MASK = np.uint32(0xFFFF)


def feistel_tables(K_R: bytes, rounds: int = FEISTEL_ROUNDS) -> np.ndarray:
    """Precompute the Feistel round functions `F_i(R)` for all 16-bit R.

    `F_i(R) = u16le(BLAKE2b(u8(i) || u16le(R), key=K_R, digest_size=2,
    person="ppw1.feistel"))`.

    Args:
        K_R: 32-byte permutation key.
        rounds: Number of rounds.

    Returns:
        uint16 array of shape `(rounds, 65536)` (read-only).
    """
    check_key(K_R, "K_R")
    if not 1 <= rounds <= 255:
        raise ValueError(f"rounds={rounds} must be in [1, 255]")
    h0 = hashlib.blake2b(key=K_R, digest_size=2, person=b"ppw1.feistel")
    tabs = np.empty((rounds, 2**_HALF), dtype=np.uint16)
    for i in range(rounds):
        prefix = bytes((i,))
        parts = []
        for r in range(2**_HALF):
            h = h0.copy()
            h.update(prefix + r.to_bytes(2, "little"))
            parts.append(h.digest())
        tabs[i] = np.frombuffer(b"".join(parts), dtype="<u2")
    tabs.setflags(write=False)
    return tabs


def _halves(v: object, name: str) -> tuple[np.ndarray, np.ndarray]:
    a = as_uint64(v, name, ADDRESS_BITS).astype(np.uint32)
    return a >> np.uint32(_HALF), a & _HALF_MASK


def permute(tabs: np.ndarray, x: object) -> np.ndarray:
    """Return `pi(x)`: `L, R = R, L ^ F_i(R)` for i = 0..rounds-1.

    Args:
        tabs: Round tables from `feistel_tables`.
        x: 32-bit inputs (scalar or array).

    Returns:
        uint32 array of the same shape.
    """
    left, right = _halves(x, "x")
    for t in tabs:
        left, right = right, left ^ t[right].astype(np.uint32)
    return (left << np.uint32(_HALF)) | right


def unpermute(tabs: np.ndarray, y: object) -> np.ndarray:
    """Return `pi^-1(y)`: `L, R = R ^ F_i(L), L` for i = rounds-1..0."""
    left, right = _halves(y, "y")
    for t in tabs[::-1]:
        left, right = right ^ t[left].astype(np.uint32), left
    return (left << np.uint32(_HALF)) | right


def _blake48(key: bytes, person: bytes, items: list[bytes]) -> np.ndarray:
    h0 = hashlib.blake2b(key=key, digest_size=6, person=person)
    out = np.empty(len(items), dtype=np.uint64)
    for i, data in enumerate(items):
        h = h0.copy()
        h.update(data)
        out[i] = int.from_bytes(h.digest(), "little")
    return out


def base48(K_base: bytes, a: object) -> np.ndarray:
    """Return `u48le(BLAKE2b(u32le(a), key=K_P^base, person="ppw1.base"))`.

    Args:
        K_base: 32-byte codeword base key.
        a: 32-bit addresses (scalar or array).

    Returns:
        uint64 array of 48-bit words, same shape as `a`.
    """
    check_key(K_base, "K_base")
    arr = as_uint64(a, "a", ADDRESS_BITS)
    items = [int(v).to_bytes(4, "little") for v in arr.ravel()]
    return _blake48(K_base, b"ppw1.base", items).reshape(arr.shape)


def mask48(K_mask: bytes, nu: object) -> np.ndarray:
    """Return `u48le(BLAKE2b(u16le(nu), key=K_P^mask, person="ppw1.mask"))`.

    Args:
        K_mask: 32-byte codeword mask key.
        nu: 16-bit nonces (scalar or array).

    Returns:
        uint64 array of 48-bit words, same shape as `nu`.
    """
    check_key(K_mask, "K_mask")
    arr = as_uint64(nu, "nu", 16)
    items = [int(v).to_bytes(2, "little") for v in arr.ravel()]
    return _blake48(K_mask, b"ppw1.mask", items).reshape(arr.shape)


def codeword(keys: KeyRing, a: object, nu: object) -> np.ndarray:
    """Return `c(a, nu) = base48(a) XOR mask48(nu)` (broadcast shapes)."""
    return base48(keys.K_P_base, a) ^ mask48(keys.K_P_mask, nu)


def chunks(c: object, K: int, width: int) -> np.ndarray:
    """Split codewords into little-end chunks `(c >> width*j) & (2^w - 1)`.

    Args:
        c: Codewords (scalar or array) in [0, 2^(K*width)).
        K: Number of chunks.
        width: Bits per chunk.

    Returns:
        int64 array of shape `c.shape + (K,)`.
    """
    if K < 1 or width < 1 or K * width > 64:
        raise ValueError(f"invalid chunking {K}x{width}")
    arr = as_uint64(c, "c", K * width)
    shifts = (np.arange(K, dtype=np.uint64) * np.uint64(width)).astype(
        np.uint64
    )
    mask = np.uint64((1 << width) - 1)
    return ((arr[..., None] >> shifts) & mask).astype(np.int64)


@dataclass(frozen=True, eq=False)
class RecordIndex:
    """One owner's record DB: addresses and codeword chunk tables.

    Rows are record order. Revoked records must stay in the index: a
    deleted record's texts would fall outside both private guards (spec
    E3). `decode_private.decode_index` adds the inverted lists.

    Attributes:
        addresses: (N,) uint32 record addresses, unique.
        base_words: (N,) uint64 `base48(addresses)`.
        base_chunks: (N, K) int64 chunks of `base_words`.
        mask_words: (2^k_P,) uint64 `mask48(nu)` for every nonce.
        mask_chunks: (2^k_P, K) int64 chunks of `mask_words`.
        width: Bits per chunk.
    """

    addresses: np.ndarray
    base_words: np.ndarray
    base_chunks: np.ndarray
    mask_words: np.ndarray
    mask_chunks: np.ndarray
    width: int

    def codewords(self, rows: object, nu: object) -> np.ndarray:
        """Return `c(addresses[rows], nu)` (broadcast shapes)."""
        r = np.asarray(rows, dtype=np.int64)
        return self.base_words[r] ^ self.mask_words[np.asarray(nu)]


def build_index(addresses: object, keys: KeyRing, p: PPWParams) -> RecordIndex:
    """Build the record index of an owner DB (§3.8, §7.2).

    Args:
        addresses: (N,) unique 32-bit record addresses in record order.
        keys: The owner's key ring.
        p: Parameters (`K`, `width`, `k_P`).

    Returns:
        The record index.
    """
    addr = as_uint64(addresses, "addresses", ADDRESS_BITS)
    if addr.ndim != 1 or addr.size == 0:
        raise ValueError("addresses must be a non-empty 1-D array")
    if np.unique(addr).size != addr.size:
        raise ValueError("addresses must be unique")
    if p.K * p.width != CODEWORD_BITS:
        raise ValueError("K*width must be 48")
    addr32 = addr.astype(np.uint32)
    base_w = base48(keys.K_P_base, addr)
    mask_w = mask48(keys.K_P_mask, np.arange(2**p.k_P))
    base_c = chunks(base_w, p.K, p.width)
    mask_c = chunks(mask_w, p.K, p.width)
    for arr in (addr32, base_w, base_c, mask_w, mask_c):
        arr.setflags(write=False)
    return RecordIndex(
        addresses=addr32,
        base_words=base_w,
        base_chunks=base_c,
        mask_words=mask_w,
        mask_chunks=mask_c,
        width=p.width,
    )


def synthetic_addresses(tabs: np.ndarray, n_records: int) -> np.ndarray:
    """Return addresses `pi(i)` of records i = 0..n_records-1 (D:L41)."""
    if not 1 <= n_records <= 2**ADDRESS_BITS:
        raise ValueError(f"n_records={n_records} outside [1, 2^32]")
    return permute(tabs, np.arange(n_records, dtype=np.uint64))


def build_synthetic_index(
    keys: KeyRing, p: PPWParams, n_records: int
) -> tuple[RecordIndex, np.ndarray]:
    """Build a synthetic owner DB of `n_records` records `a_i = pi(i)`.

    Args:
        keys: The owner's key ring.
        p: Parameters.
        n_records: Number of records N.

    Returns:
        The record index and the Feistel round tables used.
    """
    tabs = feistel_tables(keys.K_R)
    return build_index(synthetic_addresses(tabs, n_records), keys, p), tabs
