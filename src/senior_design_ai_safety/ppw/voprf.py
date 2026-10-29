"""RFC 9497 OPRF/VOPRF over ristretto255-SHA512, built on libsodium (rbcl).

Implements modeOPRF (0x00) and modeVOPRF (0x01) of RFC 9497 with the
ristretto255-SHA512 suite (RFC 9497 §4.1): contextString (§3.1),
DeriveKeyPair (§3.2.1), Blind / BlindEvaluate / Finalize / Evaluate
(§3.3.1-3.3.2), the batched DLEQ proof GenerateProof / VerifyProof /
ComputeComposites (§2.2), and expand_message_xmd with SHA-512
(RFC 9380 §5.3.1) for HashToGroup (RFC 9380 App. B) and HashToScalar.
POPRF mode is not implemented.

Group elements and scalars are passed as their canonical 32-byte
serializations (scalars little-endian, < group order); a proof is the
64-byte concatenation ``c || s``. Elements received from a peer are
validated (canonical, in the group, not the identity) and raise
``DeserializeError`` otherwise.

PPW use (spec §8.3; §15 row 32, novel): the draft's 2HashDH VOPRF
``F_k(t) = H2(t, H1(t)^k)`` is instantiated as RFC 9497 modeVOPRF,
ristretto255-SHA512, on rbcl's bundled libsodium. Finalize does not hash
pkS, so binding to the committed key comes only from VerifyProof:
``finalize`` raises ``VerifyError`` before unblinding. Research code:
timing side channels beyond libsodium's own are not addressed.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence

import rbcl

MODE_OPRF = 0x00
MODE_VOPRF = 0x01
SUITE_ID = b"ristretto255-SHA512"
GROUP_ORDER = 2**252 + 27742317777372353535851937790883648493
ELEMENT_BYTES = 32
SCALAR_BYTES = 32
PROOF_BYTES = 2 * SCALAR_BYTES
OUTPUT_BYTES = 64
MAX_INPUT_BYTES = 2**16 - 2

_SHA512_BLOCK_BYTES = 128
_SHA512_DIGEST_BYTES = 64
_IDENTITY = bytes(ELEMENT_BYTES)
_ONE = (1).to_bytes(SCALAR_BYTES, "little")
GENERATOR = rbcl.crypto_scalarmult_ristretto255_base(_ONE)


class VerifyError(Exception):
    """VOPRF proof verification failed (RFC 9497 §5.3)."""


class DeserializeError(ValueError):
    """Element or scalar bytes are not a valid canonical encoding."""


class InvalidInputError(ValueError):
    """Input hashes to the group identity (RFC 9497 §3.3.1)."""


class DeriveKeyPairError(RuntimeError):
    """DeriveKeyPair exhausted its 256 counters (RFC 9497 §3.2.1)."""


def i2osp(x: int, length: int) -> bytes:
    """Encode a nonnegative integer big-endian in ``length`` bytes (RFC 8017).

    Args:
        x: Value to encode.
        length: Output length in bytes.

    Returns:
        The big-endian encoding.

    Raises:
        ValueError: If ``x`` is negative or does not fit.
    """
    if x < 0 or x >= 256**length:
        raise ValueError(f"I2OSP: {x} does not fit in {length} bytes")
    return x.to_bytes(length, "big")


def _length_prefixed(data: bytes) -> bytes:
    return i2osp(len(data), 2) + data


def _check_mode(mode: int) -> None:
    if mode not in (MODE_OPRF, MODE_VOPRF):
        raise ValueError(f"unsupported mode {mode!r}; use OPRF or VOPRF")


def _check_input(data: bytes, name: str) -> None:
    if not isinstance(data, bytes):
        raise TypeError(f"{name} must be bytes, got {type(data).__name__}")
    if len(data) > MAX_INPUT_BYTES:
        raise ValueError(
            f"{name} has {len(data)} bytes; RFC 9497 §5.1 allows at most "
            f"{MAX_INPUT_BYTES}"
        )


def context_string(mode: int) -> bytes:
    """Return ``"OPRFV1-" || I2OSP(mode, 1) || "-" || identifier`` (§3.1).

    Args:
        mode: ``MODE_OPRF`` or ``MODE_VOPRF``.

    Returns:
        The context string for the ristretto255-SHA512 suite.
    """
    _check_mode(mode)
    return b"OPRFV1-" + i2osp(mode, 1) + b"-" + SUITE_ID


def expand_message_xmd(msg: bytes, dst: bytes, len_in_bytes: int) -> bytes:
    """Expand ``msg`` to uniform bytes with SHA-512 (RFC 9380 §5.3.1).

    Args:
        msg: Message to expand.
        dst: Domain separation tag, at most 255 bytes.
        len_in_bytes: Output length, at most 255 * 64 and 65535.

    Returns:
        ``len_in_bytes`` uniform bytes.

    Raises:
        ValueError: If the DST or the requested length is out of range.
    """
    ell = -(-len_in_bytes // _SHA512_DIGEST_BYTES)
    if len_in_bytes < 1 or ell > 255 or len_in_bytes > 65535:
        raise ValueError(f"len_in_bytes={len_in_bytes} out of range")
    if len(dst) > 255:
        raise ValueError(f"DST has {len(dst)} bytes; at most 255 allowed")
    dst_prime = dst + i2osp(len(dst), 1)
    z_pad = i2osp(0, _SHA512_BLOCK_BYTES)
    l_i_b_str = i2osp(len_in_bytes, 2)
    msg_prime = z_pad + msg + l_i_b_str + i2osp(0, 1) + dst_prime
    b_0 = hashlib.sha512(msg_prime).digest()
    b_i = hashlib.sha512(b_0 + i2osp(1, 1) + dst_prime).digest()
    blocks = [b_i]
    for i in range(2, ell + 1):
        xored = bytes(x ^ y for x, y in zip(b_0, b_i, strict=True))
        b_i = hashlib.sha512(xored + i2osp(i, 1) + dst_prime).digest()
        blocks.append(b_i)
    return b"".join(blocks)[:len_in_bytes]


def hash_to_group(msg: bytes, mode: int = MODE_VOPRF) -> bytes:
    """Hash to ristretto255 with DST ``"HashToGroup-" || contextString``.

    ``hash_to_ristretto255`` of RFC 9380 App. B: 64 bytes of
    expand_message_xmd-SHA512 mapped by the ristretto255 one-way map.

    Args:
        msg: Message to hash.
        mode: Protocol mode selecting the context string.

    Returns:
        Serialized group element.
    """
    dst = b"HashToGroup-" + context_string(mode)
    uniform = expand_message_xmd(msg, dst, 64)
    return rbcl.crypto_core_ristretto255_from_hash(uniform)


def _hash_to_scalar_dst(msg: bytes, dst: bytes) -> bytes:
    uniform = expand_message_xmd(msg, dst, 64)
    return rbcl.crypto_core_ristretto255_scalar_reduce(uniform)


def hash_to_scalar(msg: bytes, mode: int = MODE_VOPRF) -> bytes:
    """Hash to a scalar with DST ``"HashToScalar-" || contextString``.

    64 bytes of expand_message_xmd-SHA512, read little-endian and reduced
    modulo the group order (RFC 9497 §4.1).

    Args:
        msg: Message to hash.
        mode: Protocol mode selecting the context string.

    Returns:
        Serialized scalar.
    """
    return _hash_to_scalar_dst(msg, b"HashToScalar-" + context_string(mode))


def deserialize_scalar(buf: bytes) -> int:
    """Parse a canonical little-endian scalar (RFC 9497 §4.1).

    Args:
        buf: 32 bytes.

    Returns:
        The scalar as an integer in ``[0, GROUP_ORDER)``.

    Raises:
        DeserializeError: If the length is wrong or the value is not
            reduced.
    """
    if not isinstance(buf, bytes) or len(buf) != SCALAR_BYTES:
        raise DeserializeError(f"scalar must be {SCALAR_BYTES} bytes")
    value = int.from_bytes(buf, "little")
    if value >= GROUP_ORDER:
        raise DeserializeError("scalar is not reduced modulo the group order")
    return value


def _nonzero_scalar(buf: bytes, name: str) -> bytes:
    if deserialize_scalar(buf) == 0:
        raise DeserializeError(f"{name} must be a nonzero scalar")
    return buf


def validate_element(buf: bytes) -> bytes:
    """Check a serialized element as RFC 9497 DeserializeElement does.

    Args:
        buf: Candidate encoding.

    Returns:
        ``buf`` unchanged.

    Raises:
        DeserializeError: If ``buf`` is not a canonical ristretto255
            encoding or encodes the identity.
    """
    if not isinstance(buf, bytes) or len(buf) != ELEMENT_BYTES:
        raise DeserializeError(f"element must be {ELEMENT_BYTES} bytes")
    if not rbcl.crypto_core_ristretto255_is_valid_point(buf):
        raise DeserializeError("not a canonical ristretto255 encoding")
    if buf == _IDENTITY:
        raise DeserializeError("element is the group identity")
    return buf


def _mul(scalar: bytes, element: bytes) -> bytes:
    return rbcl.crypto_scalarmult_ristretto255_allow_scalar_zero(
        scalar, element
    )


def _add(a: bytes, b: bytes) -> bytes:
    return rbcl.crypto_core_ristretto255_add(a, b)


def random_scalar() -> bytes:
    """Return a uniformly random nonzero scalar (RFC 9497 §2.1).

    Returns:
        Serialized scalar.
    """
    while True:
        s = rbcl.crypto_core_ristretto255_scalar_random()
        if deserialize_scalar(s) != 0:
            return s


def derive_key_pair(
    seed: bytes, info: bytes, mode: int = MODE_VOPRF
) -> tuple[bytes, bytes]:
    """Derive ``(skS, pkS)`` deterministically (RFC 9497 §3.2.1).

    Args:
        seed: 32 secret random bytes.
        info: Public key info string.
        mode: Protocol mode selecting the context string.

    Returns:
        Serialized private scalar and public element.

    Raises:
        DeriveKeyPairError: If all 256 counters give the zero scalar.
    """
    if not isinstance(seed, bytes) or len(seed) != 32:
        raise ValueError("seed must be 32 bytes")
    _check_input(info, "info")
    derive_input = seed + _length_prefixed(info)
    dst = b"DeriveKeyPair" + context_string(mode)
    for counter in range(256):
        sk = _hash_to_scalar_dst(derive_input + i2osp(counter, 1), dst)
        if deserialize_scalar(sk) != 0:
            return sk, rbcl.crypto_scalarmult_ristretto255_base(sk)
    raise DeriveKeyPairError("no nonzero scalar in 256 counters")


def blind(
    inp: bytes,
    mode: int = MODE_VOPRF,
    blind_scalar: bytes | None = None,
) -> tuple[bytes, bytes]:
    """Blind a private input (RFC 9497 §3.3.1 Blind).

    Args:
        inp: Private input.
        mode: Protocol mode selecting the context string.
        blind_scalar: Fixed nonzero blind (test vectors); random if None.

    Returns:
        ``(blind, blindedElement)``, both serialized.

    Raises:
        InvalidInputError: If ``inp`` hashes to the identity.
    """
    _check_input(inp, "input")
    if blind_scalar is None:
        r = random_scalar()
    else:
        r = _nonzero_scalar(blind_scalar, "blind")
    input_element = hash_to_group(inp, mode)
    if input_element == _IDENTITY:
        raise InvalidInputError("input hashes to the group identity")
    return r, _mul(r, input_element)


def oprf_blind_evaluate(sk: bytes, blinded_element: bytes) -> bytes:
    """Return ``skS * blindedElement`` (RFC 9497 §3.3.1 BlindEvaluate).

    Args:
        sk: Server private scalar.
        blinded_element: Element received from the client.

    Returns:
        Serialized evaluated element.
    """
    _nonzero_scalar(sk, "skS")
    return _mul(sk, validate_element(blinded_element))


def _finalize_hash(inp: bytes, unblinded_element: bytes) -> bytes:
    hash_input = (
        _length_prefixed(inp)
        + _length_prefixed(unblinded_element)
        + b"Finalize"
    )
    return hashlib.sha512(hash_input).digest()


def oprf_finalize(
    inp: bytes, blind_scalar: bytes, evaluated_element: bytes
) -> bytes:
    """Unblind and hash without proof checks (RFC 9497 §3.3.1 Finalize).

    Args:
        inp: The private input that was blinded.
        blind_scalar: The blind returned by ``blind``.
        evaluated_element: Element returned by the server.

    Returns:
        64-byte PRF output.
    """
    _check_input(inp, "input")
    r = _nonzero_scalar(blind_scalar, "blind")
    validate_element(evaluated_element)
    r_inv = rbcl.crypto_core_ristretto255_scalar_invert(r)
    return _finalize_hash(inp, _mul(r_inv, evaluated_element))


def _compute_composites(
    b: bytes,
    c: Sequence[bytes],
    d: Sequence[bytes],
    k: bytes | None,
) -> tuple[bytes, bytes]:
    if not c or len(c) != len(d):
        raise ValueError("C and D must be non-empty and of equal length")
    if len(c) > 2**16 - 1:
        raise ValueError("batch larger than 65535 elements")
    for element in (b, *c, *d):
        validate_element(element)
    seed_dst = b"Seed-" + context_string(MODE_VOPRF)
    seed = hashlib.sha512(
        _length_prefixed(b) + _length_prefixed(seed_dst)
    ).digest()
    m = _IDENTITY
    z = _IDENTITY
    for i, (c_i, d_i) in enumerate(zip(c, d, strict=True)):
        transcript = (
            _length_prefixed(seed)
            + i2osp(i, 2)
            + _length_prefixed(c_i)
            + _length_prefixed(d_i)
            + b"Composite"
        )
        weight = hash_to_scalar(transcript, MODE_VOPRF)
        m = _add(_mul(weight, c_i), m)
        if k is None:
            z = _add(_mul(weight, d_i), z)
    if k is not None:
        z = _mul(k, m)
    return m, z


def _challenge(b: bytes, m: bytes, z: bytes, t2: bytes, t3: bytes) -> bytes:
    transcript = b"".join(_length_prefixed(x) for x in (b, m, z, t2, t3))
    return hash_to_scalar(transcript + b"Challenge", MODE_VOPRF)


def generate_proof(
    k: bytes,
    a: bytes,
    b: bytes,
    c: Sequence[bytes],
    d: Sequence[bytes],
    proof_scalar: bytes | None = None,
) -> bytes:
    """Prove ``k*A == B`` and ``k*C[i] == D[i]`` (RFC 9497 §2.2.1).

    Uses ComputeCompositesFast with the VOPRF context string.

    Args:
        k: Secret scalar.
        a: Element A (the generator in VOPRF).
        b: Element B (pkS in VOPRF).
        c: Blinded elements.
        d: Evaluated elements.
        proof_scalar: Fixed nonzero proof nonce r (test vectors); random
            if None.

    Returns:
        64-byte proof ``c || s``.
    """
    _nonzero_scalar(k, "k")
    validate_element(a)
    r = random_scalar() if proof_scalar is None else proof_scalar
    _nonzero_scalar(r, "proof scalar")
    m, z = _compute_composites(b, c, d, k)
    t2 = _mul(r, a)
    t3 = _mul(r, m)
    challenge = _challenge(b, m, z, t2, t3)
    response = rbcl.crypto_core_ristretto255_scalar_sub(
        r, rbcl.crypto_core_ristretto255_scalar_mul(challenge, k)
    )
    return challenge + response


def verify_proof(
    a: bytes,
    b: bytes,
    c: Sequence[bytes],
    d: Sequence[bytes],
    proof: bytes,
) -> bool:
    """Verify a (batched) DLEQ proof (RFC 9497 §2.2.2).

    Args:
        a: Element A (the generator in VOPRF).
        b: Element B (pkS in VOPRF).
        c: Blinded elements.
        d: Evaluated elements.
        proof: 64-byte proof ``c || s``.

    Returns:
        True iff the recomputed challenge equals the proof's challenge.

    Raises:
        DeserializeError: If the proof scalars are not canonical.
    """
    if not isinstance(proof, bytes) or len(proof) != PROOF_BYTES:
        raise DeserializeError(f"proof must be {PROOF_BYTES} bytes")
    challenge = proof[:SCALAR_BYTES]
    response = proof[SCALAR_BYTES:]
    deserialize_scalar(challenge)
    deserialize_scalar(response)
    validate_element(a)
    m, z = _compute_composites(b, c, d, None)
    t2 = _add(_mul(response, a), _mul(challenge, b))
    t3 = _add(_mul(response, m), _mul(challenge, z))
    return _challenge(b, m, z, t2, t3) == challenge


def blind_evaluate(
    sk: bytes,
    pk: bytes,
    blinded_element: bytes,
    proof_scalar: bytes | None = None,
) -> tuple[bytes, bytes]:
    """Evaluate a blinded element with a DLEQ proof (RFC 9497 §3.3.2).

    Args:
        sk: Server private scalar.
        pk: Server public element ``sk * G``.
        blinded_element: Element received from the client.
        proof_scalar: Fixed proof nonce (test vectors); random if None.

    Returns:
        ``(evaluatedElement, proof)``.

    Raises:
        ValueError: If ``pk`` is not ``sk * G``.
    """
    if rbcl.crypto_scalarmult_ristretto255_base(sk) != pk:
        raise ValueError("pkS does not match skS")
    evaluated = oprf_blind_evaluate(sk, blinded_element)
    proof = generate_proof(
        sk, GENERATOR, pk, [blinded_element], [evaluated], proof_scalar
    )
    return evaluated, proof


def finalize(
    inp: bytes,
    blind_scalar: bytes,
    evaluated_element: bytes,
    blinded_element: bytes,
    pk: bytes,
    proof: bytes,
) -> bytes:
    """Verify the proof, unblind and hash (RFC 9497 §3.3.2 Finalize).

    Args:
        inp: The private input that was blinded.
        blind_scalar: The blind returned by ``blind``.
        evaluated_element: Element returned by the server.
        blinded_element: Element sent to the server.
        pk: The server's committed public element.
        proof: Proof returned by the server.

    Returns:
        64-byte PRF output.

    Raises:
        VerifyError: If the proof does not verify under ``pk``.
        DeserializeError: If any received value is malformed.
    """
    validate_element(pk)
    validate_element(blinded_element)
    validate_element(evaluated_element)
    if not verify_proof(
        GENERATOR, pk, [blinded_element], [evaluated_element], proof
    ):
        raise VerifyError("DLEQ proof does not verify under pkS")
    return oprf_finalize(inp, blind_scalar, evaluated_element)


def evaluate(sk: bytes, inp: bytes, mode: int = MODE_VOPRF) -> bytes:
    """Compute the PRF directly with the private key (RFC 9497 Evaluate).

    Args:
        sk: Server private scalar.
        inp: Input.
        mode: Protocol mode selecting the context string.

    Returns:
        64-byte PRF output, equal to the blinded protocol's output.

    Raises:
        InvalidInputError: If ``inp`` hashes to the identity.
    """
    _check_input(inp, "input")
    _nonzero_scalar(sk, "skS")
    input_element = hash_to_group(inp, mode)
    if input_element == _IDENTITY:
        raise InvalidInputError("input hashes to the group identity")
    return _finalize_hash(inp, _mul(sk, input_element))
