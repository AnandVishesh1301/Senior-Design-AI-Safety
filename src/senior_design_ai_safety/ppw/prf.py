"""PPW keyed uniforms: BLAKE2b context seeds + SplitMix64 or AES (§3.3-3.6).

`u(seed, eta, x) = unit(mix64(k + (x+1)*GAMMA))` with
`k = mix64(seed + (eta+1)*GAMMA)`, all arithmetic mod 2^64; `unit` maps to
odd multiples of 2^-53, strictly inside (0, 1). The AES option replaces the
two mixer levels by `AES-128_{seed16}(u64le(eta) || u64le(x))[0:8]`.

Model limits (spec E10, no code impact): SplitMix streams of two hypotheses
overlap, `u(eta2, x) = u(eta1, x + d)`, when `k2 - k1 = d*GAMMA` with
`|d| < V` (about 3.5e-5 per private slot at 2^16 hypotheses); tokens with
`p < ~1e-16` can never win a race because `-log u >= 1.1e-16`.
"""

from __future__ import annotations

import hashlib
import numbers
from collections.abc import Sequence

import numpy as np

from senior_design_ai_safety.ppw.keys import check_key

GAMMA = 0x9E3779B97F4A7C15
MIX_M1 = 0xBF58476D1CE4E5B9
MIX_M2 = 0x94D049BB133111EB
CTX_CODES = frozenset("AOPLC")
TOKEN_BITS = 32
_CTX_PERSON = b"ppw1.ctx"
_CTX_AES_PERSON = b"ppw1.ctxaes"
_GAMMA64 = np.uint64(GAMMA)
_M1 = np.uint64(MIX_M1)
_M2 = np.uint64(MIX_M2)


def _is_numpy(values: object) -> bool:
    return isinstance(values, np.ndarray | np.generic)


def as_uint64(values: object, name: str, bits: int = 64) -> np.ndarray:
    """Convert integers to a uint64 array, raising on anything out of range.

    Args:
        values: Integer scalar or array-like (signed, unsigned, Python or
            numpy integer scalars); floats and bools are rejected.
        name: Name used in error messages.
        bits: Values must be < 2^bits.

    Returns:
        A uint64 array of the same shape.
    """
    a = np.asarray(values, dtype=None if _is_numpy(values) else object)
    if a.dtype.kind == "O":
        flat = a.ravel().tolist()
        for i, v in enumerate(flat):
            if isinstance(v, bool | np.bool_) or not isinstance(
                v, numbers.Integral
            ):
                raise TypeError(f"{name} must be integers, got {v!r}")
            flat[i] = v = int(v)
            if not 0 <= v < 2**64:
                raise ValueError(f"{name}={v} outside [0, 2^64)")
        a = np.array(flat, dtype=np.uint64).reshape(a.shape)
    if a.dtype.kind not in "iu":
        raise TypeError(f"{name} must be integers, got dtype {a.dtype}")
    if a.dtype.kind == "i" and a.size and a.min() < 0:
        raise ValueError(f"{name} must be >= 0")
    a = a.astype(np.uint64, copy=False)
    if bits < 64 and a.size and a.max() >= np.uint64(2**bits):
        raise ValueError(f"{name} must be < 2^{bits}")
    return a


def _mix64_inplace(z: np.ndarray) -> np.ndarray:
    z = np.asarray(z)
    tmp = np.empty_like(z)
    with np.errstate(over="ignore"):
        for shift, mult in ((30, _M1), (27, _M2), (31, None)):
            np.right_shift(z, np.uint64(shift), out=tmp)
            z ^= tmp
            if mult is not None:
                z *= mult
    return z


def mix64(z: object) -> np.ndarray:
    """Return the SplitMix64 finalizer of `z` (uint64, mod 2^64).

    Args:
        z: Integers in [0, 2^64).

    Returns:
        uint64 array of the same shape.
    """
    return _mix64_inplace(as_uint64(z, "z").copy())


def unit(z: object) -> np.ndarray:
    """Map 64-bit words to `((z >> 12) * 2 + 1) * 2^-53` (§3.5).

    Computed as `((z >> 11) | 1) * 2^-53`, the same integer.

    Args:
        z: Integers in [0, 2^64).

    Returns:
        float64 array in [2^-53, 1 - 2^-53]; every value is exact.
    """
    odd = as_uint64(z, "z") >> np.uint64(11)
    odd |= np.uint64(1)
    out = odd.astype(np.float64)
    out *= 2.0**-53
    return out


def _ctx_message(code: str, ctx: Sequence[int]) -> bytes:
    if code not in CTX_CODES:
        raise ValueError(f"code must be one of {sorted(CTX_CODES)}: {code!r}")
    if len(ctx) > 255:
        raise ValueError("context longer than 255 tokens")
    out = bytearray((ord(code), len(ctx)))
    for t in ctx:
        t = int(t)
        if not 0 <= t < 2**TOKEN_BITS:
            raise ValueError(f"token id {t} outside [0, 2^32)")
        out += t.to_bytes(4, "little")
    return bytes(out)


def ctx_seed(key: bytes, code: str, ctx: Sequence[int]) -> int:
    """Return the 64-bit BLAKE2b context seed (§3.3).

    Message `u8(code) || u8(len(ctx)) || u32le(ctx[0]) || ...`, keyed
    BLAKE2b-64 with personalization `ppw1.ctx`, read little-endian.

    Args:
        key: 32-byte layer key.
        code: 'A', 'O', 'P' (races), 'L' (layer) or 'C' (chunk).
        ctx: Context token ids, each in [0, 2^32).

    Returns:
        Seed in [0, 2^64).
    """
    check_key(key)
    digest = hashlib.blake2b(
        _ctx_message(code, ctx), key=key, digest_size=8, person=_CTX_PERSON
    ).digest()
    return int.from_bytes(digest, "little")


def ctx_seed16(key: bytes, code: str, ctx: Sequence[int]) -> bytes:
    """Return the 16-byte AES key of a context (§3.6, `ppw1.ctxaes`)."""
    check_key(key)
    return hashlib.blake2b(
        _ctx_message(code, ctx), key=key, digest_size=16, person=_CTX_AES_PERSON
    ).digest()


def _grid(hyp: object, tokens: object) -> tuple[np.ndarray, np.ndarray]:
    h = as_uint64(hyp, "hyp")
    x = as_uint64(tokens, "tokens", TOKEN_BITS)
    return h.reshape(h.shape + (1,) * x.ndim), x


def words(seed: int, hyp: object, tokens: object) -> np.ndarray:
    """Return the SplitMix64 words `z(seed, eta, x)` on a hyp x token grid.

    Args:
        seed: Context seed in [0, 2^64).
        hyp: Hypotheses eta (scalar or array) in [0, 2^64).
        tokens: Token ids (scalar or array) in [0, 2^32).

    Returns:
        uint64 array of shape `hyp.shape + tokens.shape`.
    """
    s = as_uint64(seed, "seed")
    if s.ndim:
        raise ValueError("seed must be a scalar")
    h, x = _grid(hyp, tokens)
    with np.errstate(over="ignore"):
        k = _mix64_inplace(s + (h + np.uint64(1)) * _GAMMA64)
        z = k + (x + np.uint64(1)) * _GAMMA64
    return _mix64_inplace(z)


def words_aes(seed16: bytes, hyp: object, tokens: object) -> np.ndarray:
    """Return `u64le(AES-128_{seed16}(u64le(eta) || u64le(x))[0:8])` (§3.6).

    Args:
        seed16: 16-byte AES key from `ctx_seed16`.
        hyp: Hypotheses eta (scalar or array) in [0, 2^64).
        tokens: Token ids (scalar or array) in [0, 2^32).

    Returns:
        uint64 array of shape `hyp.shape + tokens.shape`.
    """
    from cryptography.hazmat.primitives.ciphers import (
        Cipher,
        algorithms,
        modes,
    )

    if not isinstance(seed16, bytes) or len(seed16) != 16:
        raise ValueError("seed16 must be 16 bytes")
    h, x = _grid(hyp, tokens)
    shape = np.broadcast_shapes(h.shape, x.shape)
    blocks = np.empty(shape + (2,), dtype="<u8")
    blocks[..., 0] = h
    blocks[..., 1] = x
    enc = Cipher(algorithms.AES(seed16), modes.ECB()).encryptor()
    out = enc.update(blocks.tobytes()) + enc.finalize()
    ct = np.frombuffer(out, dtype="<u8").reshape(shape + (2,))
    return ct[..., 0].astype(np.uint64)


def uniforms(seed: int, hyp: object, tokens: object) -> np.ndarray:
    """Return keyed uniforms `u(seed, eta, x)` on a hyp x token grid (§3.4).

    Args:
        seed: Context seed in [0, 2^64).
        hyp: Hypotheses eta (scalar or array).
        tokens: Token ids (scalar or array) in [0, 2^32).

    Returns:
        float64 array of shape `hyp.shape + tokens.shape` in (0, 1).
    """
    return unit(words(seed, hyp, tokens))


def uniforms_aes(seed16: bytes, hyp: object, tokens: object) -> np.ndarray:
    """Return AES-PRF uniforms on a hyp x token grid (§3.6)."""
    return unit(words_aes(seed16, hyp, tokens))


def slot_words(
    key: bytes,
    code: str,
    ctx: Sequence[int],
    hyp: object,
    tokens: object,
    prf: str = "splitmix",
) -> np.ndarray:
    """Return the PRF words of one slot under the named PRF.

    Args:
        key: 32-byte layer key.
        code: Context-seed code ('A', 'O' or 'P' for races).
        ctx: Context token ids.
        hyp: Hypotheses eta (scalar or array).
        tokens: Token ids (scalar or array).
        prf: 'splitmix' or 'aes'.

    Returns:
        uint64 array of shape `hyp.shape + tokens.shape`.
    """
    if prf == "splitmix":
        return words(ctx_seed(key, code, ctx), hyp, tokens)
    if prf == "aes":
        return words_aes(ctx_seed16(key, code, ctx), hyp, tokens)
    raise ValueError(f"unknown prf {prf!r}")


def slot_uniforms(
    key: bytes,
    code: str,
    ctx: Sequence[int],
    hyp: object,
    tokens: object,
    prf: str = "splitmix",
) -> np.ndarray:
    """Return the uniforms of one slot under the named PRF (`slot_words`)."""
    return unit(slot_words(key, code, ctx, hyp, tokens, prf))
