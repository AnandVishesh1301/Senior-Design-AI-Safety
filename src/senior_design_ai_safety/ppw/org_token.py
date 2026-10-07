"""PPW anonymous org tokens: VOPRF issuance, 56-bit payload, verification.

Anonymous-token organization mode of the PPW draft (D:L121-127; spec
§8.3). A member blinds its token input, the org issuer blind-evaluates it
with a DLEQ proof under the epoch key (RFC 9497 modeVOPRF, ``voprf``), and
the member finalizes and keeps a 32-bit tag. Each message carries a fresh
56-bit payload ``(id << 32) | tag`` as four 14-bit chunks in org slots.
The recipient list-decodes the best payloads from per-chunk score tables
and sends ``(epoch, id, tag)`` candidates (never the text) to a designated
verification service, which recomputes the tag with the epoch's secret
key and keeps a spent-token registry.

Novel reconstruction choices (spec §15 rows 27-32; the draft gives only
the bit sizes):

- 27: the OPRF input is the token itself,
  ``b"PPW1-orgtok" || org_id || u32be(epoch) || u24be(id)``.
- 28: the tag is the first 4 bytes (big-endian) of the RFC 9497 output.
- 29: payload ``P = (id << 32) | tag``; chunk ``j = (P >> 14j) & 0x3FFF``.
- 30: list decoding is the exact k-best of the chunk-score sum (heap over
  sorted-rank tuples with a visited set).
- 31: the registry maps ``(epoch, id)`` to a SHA-256 digest of the
  verified token-id sequence: re-verifying the same artifact is
  idempotent; another artifact with a spent token is a REPLAY.
- 32: RFC 9497 VOPRF, ristretto255-SHA512, on rbcl.

Further novel encodings: the DeriveKeyPair info string
(``b"PPW1-orgtok-key" || org_id || u32be(epoch)``) and the text digest
(SHA-256 of ``b"PPW1-textdigest" || u32le(token)...``). The service
raises when given more candidates than its limit instead of truncating,
and the limit counts claims (payloads x epochs), so the bound stays
64 * 2^-32 for any number of epochs searched (spec verifier E6).
"""

from __future__ import annotations

import hashlib
import heapq
import math
import operator
import secrets
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from types import MappingProxyType

import numpy as np

from senior_design_ai_safety.ppw import keys, voprf
from senior_design_ai_safety.ppw.params import ORG_PAYLOAD_BITS

TOKEN_DOMAIN = b"PPW1-orgtok"
KEY_INFO_DOMAIN = b"PPW1-orgtok-key"
TEXT_DIGEST_DOMAIN = b"PPW1-textdigest"
ID_BITS = 24
TAG_BITS = 32
EPOCH_BITS = 32
ORG_TOKEN_CHUNKS = 4
ORG_TOKEN_WIDTH = 14
MAX_CANDIDATES = 64
DIGEST_BYTES = 32


def _check_uint(value: int, bits: int, name: str) -> int:
    if isinstance(value, bool):
        raise TypeError(f"{name} must be an int, got {value!r}")
    value = operator.index(value)
    if not 0 <= value < 1 << bits:
        raise ValueError(f"{name}={value} outside [0, 2^{bits})")
    return value


def _check_org_id(org_id: bytes) -> None:
    if not isinstance(org_id, bytes) or not org_id:
        raise ValueError("org_id must be non-empty bytes")


def token_input(org_id: bytes, epoch: int, token_id: int) -> bytes:
    """Return the OPRF input ``PPW1-orgtok || org || u32be(e) || u24be(id)``.

    Args:
        org_id: Organization identifier.
        epoch: Key epoch.
        token_id: 24-bit token identifier.

    Returns:
        The token input bytes.
    """
    _check_org_id(org_id)
    epoch = _check_uint(epoch, EPOCH_BITS, "epoch")
    token_id = _check_uint(token_id, ID_BITS, "token_id")
    return (
        TOKEN_DOMAIN
        + org_id
        + epoch.to_bytes(4, "big")
        + token_id.to_bytes(3, "big")
    )


def issuer_key_pair(
    org_root: bytes, org_id: bytes, epoch: int
) -> tuple[bytes, bytes]:
    """Derive the epoch's VOPRF key pair ``(skS, pkS)``.

    RFC 9497 DeriveKeyPair with seed ``keys.org_oprf_seed(org_root,
    epoch)`` and info ``PPW1-orgtok-key || org_id || u32be(epoch)``.

    Args:
        org_root: Org root secret ``K_O^root``.
        org_id: Organization identifier.
        epoch: Key epoch.

    Returns:
        Serialized private scalar and public element.
    """
    _check_org_id(org_id)
    epoch = _check_uint(epoch, EPOCH_BITS, "epoch")
    info = KEY_INFO_DOMAIN + org_id + epoch.to_bytes(4, "big")
    return voprf.derive_key_pair(keys.org_oprf_seed(org_root, epoch), info)


def tag_from_output(output: bytes) -> int:
    """Return the 32-bit tag: the first 4 bytes of the output, big-endian.

    Args:
        output: 64-byte RFC 9497 PRF output.

    Returns:
        The tag.
    """
    if not isinstance(output, bytes) or len(output) != voprf.OUTPUT_BYTES:
        raise ValueError(f"output must be {voprf.OUTPUT_BYTES} bytes")
    return int.from_bytes(output[:4], "big")


def token_tag(sk: bytes, org_id: bytes, epoch: int, token_id: int) -> int:
    """Compute a token's tag directly with the epoch secret key (Evaluate).

    Args:
        sk: Epoch private scalar.
        org_id: Organization identifier.
        epoch: Key epoch.
        token_id: 24-bit token identifier.

    Returns:
        The 32-bit tag.
    """
    out = voprf.evaluate(sk, token_input(org_id, epoch, token_id))
    return tag_from_output(out)


def pack_payload(token_id: int, tag: int) -> int:
    """Return the 56-bit payload ``(token_id << 32) | tag``.

    Args:
        token_id: 24-bit token identifier.
        tag: 32-bit tag.

    Returns:
        The payload.
    """
    token_id = _check_uint(token_id, ID_BITS, "token_id")
    tag = _check_uint(tag, TAG_BITS, "tag")
    return (token_id << TAG_BITS) | tag


def unpack_payload(payload: int) -> tuple[int, int]:
    """Split a 56-bit payload into ``(token_id, tag)``.

    Args:
        payload: 56-bit payload.

    Returns:
        The token identifier and tag.
    """
    payload = _check_uint(payload, ORG_PAYLOAD_BITS, "payload")
    return payload >> TAG_BITS, payload & ((1 << TAG_BITS) - 1)


def _check_layout(n_chunks: int, width: int) -> None:
    if n_chunks < 1 or width < 1 or n_chunks * width != ORG_PAYLOAD_BITS:
        raise ValueError(
            f"{n_chunks} chunks x {width} bits must equal {ORG_PAYLOAD_BITS}"
        )


def payload_chunks(
    payload: int,
    n_chunks: int = ORG_TOKEN_CHUNKS,
    width: int = ORG_TOKEN_WIDTH,
) -> np.ndarray:
    """Split a payload into little-end chunks ``(P >> width*j) & mask``.

    Args:
        payload: 56-bit payload.
        n_chunks: Number of chunks.
        width: Bits per chunk (``n_chunks * width == 56``).

    Returns:
        ``(n_chunks,)`` int64 chunk values.
    """
    _check_layout(n_chunks, width)
    payload = _check_uint(payload, ORG_PAYLOAD_BITS, "payload")
    mask = (1 << width) - 1
    return np.array(
        [(payload >> (width * j)) & mask for j in range(n_chunks)],
        dtype=np.int64,
    )


def payload_from_chunks(
    chunks: Sequence[int] | np.ndarray, width: int = ORG_TOKEN_WIDTH
) -> int:
    """Reassemble a payload from its little-end chunks.

    Args:
        chunks: Chunk values, chunk 0 first.
        width: Bits per chunk (``len(chunks) * width == 56``).

    Returns:
        The payload.
    """
    _check_layout(len(chunks), width)
    payload = 0
    for j, value in enumerate(chunks):
        payload |= _check_uint(value, width, f"chunk {j}") << (width * j)
    return payload


@dataclass(frozen=True)
class OrgToken:
    """An issued anonymous org token.

    Attributes:
        org_id: Organization identifier.
        epoch: Key epoch.
        token_id: 24-bit token identifier.
        tag: 32-bit tag (first 4 output bytes).
    """

    org_id: bytes
    epoch: int
    token_id: int
    tag: int

    def __post_init__(self) -> None:
        _check_org_id(self.org_id)
        _check_uint(self.epoch, EPOCH_BITS, "epoch")
        _check_uint(self.token_id, ID_BITS, "token_id")
        _check_uint(self.tag, TAG_BITS, "tag")

    @property
    def payload(self) -> int:
        """The 56-bit payload ``(token_id << 32) | tag``."""
        return pack_payload(self.token_id, self.tag)


@dataclass(frozen=True)
class TokenRequest:
    """A member's blinded token request and its private blinding state.

    Attributes:
        org_id: Organization identifier.
        epoch: Key epoch.
        token_id: 24-bit token identifier.
        blind: Secret blind scalar.
        blinded_element: Element sent to the issuer.
    """

    org_id: bytes
    epoch: int
    token_id: int
    blind: bytes = field(repr=False)
    blinded_element: bytes


def request_token(
    org_id: bytes,
    epoch: int,
    token_id: int | None = None,
    blind_scalar: bytes | None = None,
) -> TokenRequest:
    """Blind a token input on the member side.

    Args:
        org_id: Organization identifier.
        epoch: Key epoch.
        token_id: 24-bit identifier; uniform from ``secrets`` if None.
        blind_scalar: Fixed blind (tests); random if None.

    Returns:
        The request to keep locally; send ``blinded_element`` only.
    """
    if token_id is None:
        token_id = secrets.randbelow(1 << ID_BITS)
    inp = token_input(org_id, epoch, token_id)
    blind, blinded = voprf.blind(inp, blind_scalar=blind_scalar)
    return TokenRequest(org_id, epoch, token_id, blind, blinded)


def finalize_token(
    request: TokenRequest,
    evaluated_element: bytes,
    proof: bytes,
    pk: bytes,
) -> OrgToken:
    """Verify the issuer's proof, unblind and derive the token's tag.

    Args:
        request: The member's request.
        evaluated_element: Element returned by the issuer.
        proof: DLEQ proof returned by the issuer.
        pk: The org's committed epoch public key.

    Returns:
        The issued token.

    Raises:
        voprf.VerifyError: If the proof does not verify under ``pk``.
    """
    inp = token_input(request.org_id, request.epoch, request.token_id)
    out = voprf.finalize(
        inp,
        request.blind,
        evaluated_element,
        request.blinded_element,
        pk,
        proof,
    )
    return OrgToken(
        request.org_id, request.epoch, request.token_id, tag_from_output(out)
    )


def issue_token(
    sk: bytes,
    pk: bytes,
    org_id: bytes,
    epoch: int,
    token_id: int | None = None,
) -> OrgToken:
    """Run the full blind-issuance flow (member and issuer) in-process.

    Args:
        sk: Issuer epoch private scalar.
        pk: Issuer epoch public element.
        org_id: Organization identifier.
        epoch: Key epoch.
        token_id: 24-bit identifier; uniform from ``secrets`` if None.

    Returns:
        The issued token.
    """
    request = request_token(org_id, epoch, token_id)
    evaluated, proof = voprf.blind_evaluate(sk, pk, request.blinded_element)
    return finalize_token(request, evaluated, proof, pk)


@dataclass(frozen=True)
class PayloadCandidate:
    """A list-decoded payload and its summed chunk score.

    Attributes:
        payload: Packed chunk values, ``sum_j v_j << (width * j)``.
        score: ``sum_j tables[j, v_j]``.
    """

    payload: int
    score: float


def list_decode(
    tables: np.ndarray, k: int = MAX_CANDIDATES
) -> tuple[PayloadCandidate, ...]:
    """Return the exact k payloads with the largest summed chunk scores.

    k-best combination of the per-chunk lists sorted by score: a max-heap
    over rank tuples, seeded with the all-best tuple, pushing each popped
    tuple's single-step successors once (visited set). Scores must be
    oriented so that larger is more evidence. Ties are broken
    deterministically by rank tuple (lower values first within a chunk).

    Args:
        tables: ``(n_chunks, 2^width)`` score per chunk value.
        k: Number of payloads, at most ``(2^width)^n_chunks``.

    Returns:
        Candidates in nonincreasing score order.

    Raises:
        ValueError: If the tables are not 2-D with a power-of-two width,
            contain non-finite values, or ``k`` is out of range.
    """
    t = np.asarray(tables, dtype=np.float64)
    if t.ndim != 2 or t.shape[0] < 1:
        raise ValueError(f"tables must be 2-D (n_chunks, 2^w), got {t.shape}")
    n_chunks, size = t.shape
    width = size.bit_length() - 1
    if size < 2 or size != 1 << width:
        raise ValueError(f"table width {size} is not a power of two >= 2")
    if not np.isfinite(t).all():
        raise ValueError("tables must be finite")
    if not isinstance(k, int) or not 1 <= k <= size**n_chunks:
        raise ValueError(f"k={k!r} outside [1, {size}^{n_chunks}]")
    order = np.argsort(-t, axis=1, kind="stable")
    ranked = np.take_along_axis(t, order, axis=1).tolist()
    order_list = order.tolist()

    def total(ranks: tuple[int, ...]) -> float:
        s = 0.0
        for j, r in enumerate(ranks):
            s += ranked[j][r]
        return s

    start = (0,) * n_chunks
    heap = [(-total(start), start)]
    visited = {start}
    out: list[PayloadCandidate] = []
    while len(out) < k:
        neg_score, ranks = heapq.heappop(heap)
        payload = 0
        for j, r in enumerate(ranks):
            payload |= order_list[j][r] << (width * j)
        out.append(PayloadCandidate(payload, -neg_score))
        for j in range(n_chunks):
            if ranks[j] + 1 < size:
                nxt = ranks[:j] + (ranks[j] + 1,) + ranks[j + 1 :]
                if nxt not in visited:
                    visited.add(nxt)
                    heapq.heappush(heap, (-total(nxt), nxt))
    return tuple(out)


@dataclass(frozen=True)
class TokenCandidate:
    """A token claim sent to the verification service.

    Attributes:
        epoch: Key epoch.
        token_id: 24-bit token identifier.
        tag: 32-bit tag.
    """

    epoch: int
    token_id: int
    tag: int

    def __post_init__(self) -> None:
        _check_uint(self.epoch, EPOCH_BITS, "epoch")
        _check_uint(self.token_id, ID_BITS, "token_id")
        _check_uint(self.tag, TAG_BITS, "tag")


def token_candidates(
    decoded: Sequence[PayloadCandidate], epochs: Sequence[int]
) -> tuple[TokenCandidate, ...]:
    """Expand decoded payloads into ``(epoch, id, tag)`` claims.

    A payload means something only for the epochs whose carrier key it
    was decoded under. Carrier keys differ per epoch
    (``keys.org_carrier_key``), so decode per epoch and pass that one
    epoch, as ``decode.org_token_test`` does; claims under other epochs
    only spend tag checks.

    Args:
        decoded: List-decoded 56-bit payloads, best first; at most
            ``64 // E_s`` of them to stay within the service limit.
        epochs: Epochs searched (``E_s`` of them).

    Returns:
        Payload-major claims: every epoch of the best payload first.
    """
    if not epochs:
        raise ValueError("epochs must be non-empty")
    out = []
    for cand in decoded:
        token_id, tag = unpack_payload(cand.payload)
        out.extend(TokenCandidate(e, token_id, tag) for e in epochs)
    return tuple(out)


def text_digest(token_ids: Sequence[int] | np.ndarray) -> bytes:
    """Return the registry digest of a verified token-id sequence.

    Args:
        token_ids: Token ids of the verified artifact, each < 2^32.

    Returns:
        SHA-256 of ``PPW1-textdigest || u32le(t_0) || u32le(t_1) ...``.
    """
    body = b"".join(
        _check_uint(t, 32, "token id").to_bytes(4, "little") for t in token_ids
    )
    return hashlib.sha256(TEXT_DIGEST_DOMAIN + body).digest()


def random_tag_acceptance_bound(n_checks: int = MAX_CANDIDATES) -> float:
    """Return the per-text random-tag acceptance bound ``n_checks * 2^-32``.

    Union bound over the tag checks a foreign text can trigger (D:L127;
    spec §8.3): each check of a tag independent of the PRF passes with
    probability 2^-32. ``n_checks`` counts claims, i.e. payloads x epochs
    searched; the draft's 1.49e-8 is 64 checks in total (verifier E6), so
    with ``E_s`` epochs send ``64 // E_s`` payloads per epoch.

    Args:
        n_checks: Tag checks per text.

    Returns:
        The bound, capped at 1.
    """
    if isinstance(n_checks, bool) or not isinstance(n_checks, int):
        raise ValueError(f"n_checks={n_checks!r} must be a positive int")
    if n_checks < 1:
        raise ValueError(f"n_checks={n_checks} must be a positive int")
    return min(1.0, math.ldexp(n_checks, -TAG_BITS))


class VerificationStatus(StrEnum):
    """Outcome of a token verification."""

    MEMBER = "member"
    NOT_VERIFIED = "not_verified"
    REPLAY = "replay"


@dataclass(frozen=True)
class VerificationResult:
    """Service answer for one artifact.

    Attributes:
        status: MEMBER, NOT_VERIFIED or REPLAY.
        candidate: The claim whose tag verified; None if NOT_VERIFIED.
        n_checked: Tag recomputations performed.
    """

    status: VerificationStatus
    candidate: TokenCandidate | None
    n_checked: int


class VerificationService:
    """In-memory designated verifier of one org's anonymous tokens.

    Holds the VOPRF secret key of each live epoch and the spent-token
    registry ``(epoch, id) -> text digest``. Claims for epochs it does not
    hold (rotated out) are skipped. At most ``max_candidates`` claims
    (payloads x epochs) per call, so random-tag acceptance per text is at
    most ``random_tag_acceptance_bound(max_candidates)``; the default 64
    is D:L127's "at most 64 fresh candidate checks" (verifier E6).

    Caveats (D:L127; verifier E6): any carrier-key holder can list-decode
    a member's payload, so a replayer whose copy reaches the service first
    gets MEMBER and the honest original then gets REPLAY; and a verbatim
    copy of a verified artifact has the same digest and re-verifies.
    """

    def __init__(
        self,
        org_id: bytes,
        epoch_keys: Mapping[int, bytes],
        max_candidates: int = MAX_CANDIDATES,
    ) -> None:
        """Create the service.

        Args:
            org_id: Organization identifier.
            epoch_keys: Epoch to VOPRF private scalar.
            max_candidates: Most claims (payloads x epochs) accepted per
                ``verify`` call.
        """
        _check_org_id(org_id)
        if not epoch_keys:
            raise ValueError("epoch_keys must be non-empty")
        for epoch, sk in epoch_keys.items():
            _check_uint(epoch, EPOCH_BITS, "epoch")
            if voprf.deserialize_scalar(sk) == 0:
                raise ValueError(f"epoch {epoch} key is the zero scalar")
        if isinstance(max_candidates, bool) or max_candidates < 1:
            raise ValueError("max_candidates must be a positive int")
        self._org_id = org_id
        self._keys = dict(epoch_keys)
        self._max_candidates = max_candidates
        self._spent: dict[tuple[int, int], bytes] = {}

    @property
    def spent(self) -> Mapping[tuple[int, int], bytes]:
        """Read-only view of the spent-token registry."""
        return MappingProxyType(self._spent)

    def verify(
        self, candidates: Sequence[TokenCandidate], digest: bytes
    ) -> VerificationResult:
        """Check claims in order; the first valid tag decides the outcome.

        Args:
            candidates: Claims, best first.
            digest: ``text_digest`` of the artifact being verified.

        Returns:
            MEMBER (token recorded as spent by this artifact), REPLAY
            (token already spent by another artifact) or NOT_VERIFIED.

        Raises:
            ValueError: If there are more claims than ``max_candidates`` or
                the digest is not 32 bytes.
        """
        if len(candidates) > self._max_candidates:
            raise ValueError(
                f"{len(candidates)} candidates exceed the limit of "
                f"{self._max_candidates}"
            )
        if not isinstance(digest, bytes) or len(digest) != DIGEST_BYTES:
            raise ValueError(f"digest must be {DIGEST_BYTES} bytes")
        n_checked = 0
        for cand in candidates:
            if not isinstance(cand, TokenCandidate):
                raise TypeError(f"expected TokenCandidate, got {cand!r}")
            sk = self._keys.get(cand.epoch)
            if sk is None:
                continue
            n_checked += 1
            if token_tag(sk, self._org_id, cand.epoch, cand.token_id) != (
                cand.tag
            ):
                continue
            key = (cand.epoch, cand.token_id)
            prior = self._spent.get(key)
            if prior is not None and prior != digest:
                return VerificationResult(
                    VerificationStatus.REPLAY, cand, n_checked
                )
            self._spent[key] = digest
            return VerificationResult(
                VerificationStatus.MEMBER, cand, n_checked
            )
        return VerificationResult(
            VerificationStatus.NOT_VERIFIED, None, n_checked
        )
