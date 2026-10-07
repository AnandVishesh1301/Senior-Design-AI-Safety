from __future__ import annotations

import hashlib
import itertools

import numpy as np
import pytest

from senior_design_ai_safety.ppw import org_token as ot
from senior_design_ai_safety.ppw import voprf

ORG = b"acme"
ORG_ROOT = bytes(range(32))
BLIND = bytes.fromhex(
    "64d37aed22a27f5191de1c1d69fadb899d8862b58eb4220029e036ec4c1f6706"
)


@pytest.fixture(scope="module")
def epoch0_keys() -> tuple[bytes, bytes]:
    return ot.issuer_key_pair(ORG_ROOT, ORG, 0)


def _brute_force(t: np.ndarray, k: int) -> list[tuple[int, float]]:
    n_chunks, size = t.shape
    width = size.bit_length() - 1
    rows = []
    for values in itertools.product(range(size), repeat=n_chunks):
        score = 0.0
        for j, v in enumerate(values):
            score += float(t[j, v])
        payload = sum(v << (width * j) for j, v in enumerate(values))
        rows.append((payload, score))
    rows.sort(key=lambda r: -r[1])
    return rows[:k]


def _planted_tables(payload: int, seed: int, bump: float) -> np.ndarray:
    rng = np.random.default_rng(seed)
    tables = rng.normal(size=(ot.ORG_TOKEN_CHUNKS, 1 << ot.ORG_TOKEN_WIDTH))
    for j, v in enumerate(ot.payload_chunks(payload)):
        tables[j, v] += bump
    return tables


def test_pack_payload_spec_golden_matches() -> None:
    payload = ot.pack_payload(0xABCDEF, 0x12345678)
    assert payload == 0xABCDEF12345678
    assert ot.payload_chunks(payload).tolist() == [
        0x1678,
        0x8D1,
        0x1EF1,
        0x2AF3,
    ]
    assert ot.unpack_payload(payload) == (0xABCDEF, 0x12345678)


def test_payload_from_chunks_round_trip_restores_payload() -> None:
    rng = np.random.default_rng(0)
    for payload in rng.integers(0, 2**56, size=50, dtype=np.int64):
        chunks = ot.payload_chunks(int(payload))
        assert ot.payload_from_chunks(chunks) == int(payload)


def test_payload_chunks_alternative_layout_round_trips() -> None:
    payload = 0xABCDEF12345678
    chunks = ot.payload_chunks(payload, n_chunks=8, width=7)
    assert chunks[0] == payload & 0x7F
    assert ot.payload_from_chunks(chunks, width=7) == payload


@pytest.mark.parametrize(
    ("token_id", "tag"),
    [(1 << 24, 0), (0, 1 << 32), (-1, 0), (0, -1)],
)
def test_pack_payload_out_of_range_raises(token_id: int, tag: int) -> None:
    with pytest.raises(ValueError):
        ot.pack_payload(token_id, tag)


def test_payload_chunks_wrong_layout_or_range_raises() -> None:
    with pytest.raises(ValueError):
        ot.payload_chunks(1, n_chunks=3, width=16)
    with pytest.raises(ValueError):
        ot.payload_chunks(1 << 56)
    with pytest.raises(ValueError):
        ot.payload_from_chunks([1 << 14, 0, 0, 0])


def test_token_input_encoding_matches_hand_bytes() -> None:
    expected = b"PPW1-orgtok" + b"acme" + b"\x00\x00\x00\x01" + b"\xab\xcd\xef"
    assert ot.token_input(ORG, 1, 0xABCDEF) == expected


@pytest.mark.parametrize(
    ("org_id", "epoch", "token_id"),
    [(b"", 0, 0), (ORG, 1 << 32, 0), (ORG, 0, 1 << 24), (ORG, True, 0)],
)
def test_token_input_invalid_raises(
    org_id: bytes, epoch: int, token_id: int
) -> None:
    with pytest.raises((ValueError, TypeError)):
        ot.token_input(org_id, epoch, token_id)


def test_tag_from_output_reads_first_four_bytes_big_endian() -> None:
    out = bytes([0x12, 0x34, 0x56, 0x78]) + bytes(60)
    assert ot.tag_from_output(out) == 0x12345678
    with pytest.raises(ValueError):
        ot.tag_from_output(bytes(32))


def test_issuer_key_pair_deterministic_and_epoch_specific(
    epoch0_keys: tuple[bytes, bytes],
) -> None:
    sk0, pk0 = epoch0_keys
    assert ot.issuer_key_pair(ORG_ROOT, ORG, 0) == (sk0, pk0)
    sk1, pk1 = ot.issuer_key_pair(ORG_ROOT, ORG, 1)
    assert (sk1, pk1) != (sk0, pk0)
    assert ot.issuer_key_pair(ORG_ROOT, b"other", 0) != (sk0, pk0)
    assert voprf.oprf_blind_evaluate(sk0, voprf.GENERATOR) == pk0


def test_issue_token_blind_flow_matches_server_evaluate(
    epoch0_keys: tuple[bytes, bytes],
) -> None:
    sk, pk = epoch0_keys
    token = ot.issue_token(sk, pk, ORG, 0, token_id=0xABCDEF)
    assert token.tag == ot.token_tag(sk, ORG, 0, 0xABCDEF)
    assert token.payload == (0xABCDEF << 32) | token.tag


def test_request_token_fixed_blind_is_deterministic() -> None:
    a = ot.request_token(ORG, 0, 7, blind_scalar=BLIND)
    b = ot.request_token(ORG, 0, 7, blind_scalar=BLIND)
    assert a == b
    assert "blind=" not in repr(a)


def test_request_token_random_blinds_unlink_but_same_tag(
    epoch0_keys: tuple[bytes, bytes],
) -> None:
    sk, pk = epoch0_keys
    tags = set()
    blinded = set()
    for _ in range(3):
        req = ot.request_token(ORG, 0, 42)
        evaluated, proof = voprf.blind_evaluate(sk, pk, req.blinded_element)
        blinded.add(req.blinded_element)
        tags.add(ot.finalize_token(req, evaluated, proof, pk).tag)
    assert len(blinded) == 3
    assert tags == {ot.token_tag(sk, ORG, 0, 42)}


def test_request_token_default_id_in_range() -> None:
    req = ot.request_token(ORG, 0)
    assert 0 <= req.token_id < 1 << 24


def test_finalize_token_substituted_issuer_key_raises(
    epoch0_keys: tuple[bytes, bytes],
) -> None:
    _, pk = epoch0_keys
    rogue_sk, rogue_pk = ot.issuer_key_pair(ORG_ROOT, ORG, 9)
    req = ot.request_token(ORG, 0, 5, blind_scalar=BLIND)
    evaluated, proof = voprf.blind_evaluate(
        rogue_sk, rogue_pk, req.blinded_element
    )
    with pytest.raises(voprf.VerifyError):
        ot.finalize_token(req, evaluated, proof, pk)


@pytest.mark.parametrize(
    ("n_chunks", "size", "k"),
    [(4, 4, 256), (3, 8, 64), (2, 16, 20), (1, 32, 32), (4, 2, 7)],
)
@pytest.mark.parametrize("seed", range(5))
def test_list_decode_continuous_tables_equal_brute_force(
    n_chunks: int, size: int, k: int, seed: int
) -> None:
    rng = np.random.default_rng(seed)
    t = rng.normal(size=(n_chunks, size))
    got = [(c.payload, c.score) for c in ot.list_decode(t, k)]
    assert got == _brute_force(t, k)


@pytest.mark.parametrize("seed", range(5))
def test_list_decode_tied_integer_tables_match_brute_force_scores(
    seed: int,
) -> None:
    rng = np.random.default_rng(100 + seed)
    t = rng.integers(0, 3, size=(3, 8)).astype(np.float64)
    k = 40
    got = ot.list_decode(t, k)
    want = _brute_force(t, k)
    assert [c.score for c in got] == [s for _, s in want]
    assert len({c.payload for c in got}) == k
    for c in got:
        values = [(c.payload >> (3 * j)) & 7 for j in range(3)]
        assert c.score == sum(t[j, v] for j, v in enumerate(values))
    assert ot.list_decode(t, k) == got


def test_list_decode_full_size_planted_payload_ranks_first() -> None:
    payload = ot.pack_payload(0x123456, 0x9ABCDEF0)
    tables = _planted_tables(payload, seed=1, bump=10.0)
    got = ot.list_decode(tables, ot.MAX_CANDIDATES)
    assert len(got) == ot.MAX_CANDIDATES
    assert got[0].payload == payload
    scores = [c.score for c in got]
    assert scores == sorted(scores, reverse=True)
    assert len({c.payload for c in got}) == ot.MAX_CANDIDATES


def test_list_decode_full_size_top1_is_per_chunk_argmax() -> None:
    rng = np.random.default_rng(2)
    tables = rng.normal(size=(4, 1 << 14))
    best = ot.list_decode(tables, 1)[0]
    assert best.payload == ot.payload_from_chunks(tables.argmax(axis=1))
    assert best.score == pytest.approx(tables.max(axis=1).sum(), abs=1e-12)


@pytest.mark.parametrize(
    ("tables", "k"),
    [
        (np.zeros(8), 1),
        (np.zeros((2, 6)), 1),
        (np.zeros((2, 1)), 1),
        (np.array([[0.0, np.nan], [0.0, 1.0]]), 1),
        (np.array([[0.0, np.inf], [0.0, 1.0]]), 1),
        (np.zeros((2, 4)), 0),
        (np.zeros((2, 4)), 17),
    ],
    ids=["1d", "not-pow2", "width0", "nan", "inf", "k0", "k-too-big"],
)
def test_list_decode_invalid_input_raises(tables: np.ndarray, k: int) -> None:
    with pytest.raises(ValueError):
        ot.list_decode(tables, k)


def test_token_candidates_expand_payload_major() -> None:
    decoded = [
        ot.PayloadCandidate(ot.pack_payload(1, 2), 5.0),
        ot.PayloadCandidate(ot.pack_payload(3, 4), 4.0),
    ]
    got = ot.token_candidates(decoded, [7, 6])
    assert got == (
        ot.TokenCandidate(7, 1, 2),
        ot.TokenCandidate(6, 1, 2),
        ot.TokenCandidate(7, 3, 4),
        ot.TokenCandidate(6, 3, 4),
    )
    with pytest.raises(ValueError):
        ot.token_candidates(decoded, [])


def test_text_digest_matches_hand_encoding_and_is_order_sensitive() -> None:
    body = (1).to_bytes(4, "little") + (2**32 - 1).to_bytes(4, "little")
    expected = hashlib.sha256(b"PPW1-textdigest" + body).digest()
    assert ot.text_digest([1, 2**32 - 1]) == expected
    assert ot.text_digest(np.array([1, 2**32 - 1])) == expected
    assert ot.text_digest([2, 1]) != ot.text_digest([1, 2])
    with pytest.raises(ValueError):
        ot.text_digest([2**32])


def test_random_tag_acceptance_bound_spec_golden() -> None:
    assert ot.random_tag_acceptance_bound() == 1.4901161193847656e-08
    assert ot.random_tag_acceptance_bound(128) == 2 * 1.4901161193847656e-08
    assert ot.random_tag_acceptance_bound(2**32) == 1.0


@pytest.mark.parametrize("n_checks", [0, -1, True, 64.0])
def test_random_tag_acceptance_bound_invalid_raises(n_checks: int) -> None:
    with pytest.raises(ValueError):
        ot.random_tag_acceptance_bound(n_checks)


def _service(epoch0_keys: tuple[bytes, bytes]) -> ot.VerificationService:
    return ot.VerificationService(ORG, {0: epoch0_keys[0]})


def test_service_valid_token_returns_member_and_records_spent(
    epoch0_keys: tuple[bytes, bytes],
) -> None:
    sk, pk = epoch0_keys
    token = ot.issue_token(sk, pk, ORG, 0, token_id=11)
    service = _service(epoch0_keys)
    digest = ot.text_digest([1, 2, 3])
    claim = ot.TokenCandidate(0, token.token_id, token.tag)
    result = service.verify([claim], digest)
    assert result == ot.VerificationResult(
        ot.VerificationStatus.MEMBER, claim, 1
    )
    assert dict(service.spent) == {(0, 11): digest}


def test_service_same_artifact_reverified_is_idempotent(
    epoch0_keys: tuple[bytes, bytes],
) -> None:
    sk, pk = epoch0_keys
    token = ot.issue_token(sk, pk, ORG, 0, token_id=12)
    service = _service(epoch0_keys)
    digest = ot.text_digest([4, 5])
    claim = ot.TokenCandidate(0, token.token_id, token.tag)
    first = service.verify([claim], digest)
    second = service.verify([claim], digest)
    assert first.status is ot.VerificationStatus.MEMBER
    assert second.status is ot.VerificationStatus.MEMBER


def test_service_spent_token_other_artifact_returns_replay(
    epoch0_keys: tuple[bytes, bytes],
) -> None:
    sk, pk = epoch0_keys
    token = ot.issue_token(sk, pk, ORG, 0, token_id=13)
    service = _service(epoch0_keys)
    claim = ot.TokenCandidate(0, token.token_id, token.tag)
    first_digest = ot.text_digest([1])
    service.verify([claim], first_digest)
    result = service.verify([claim], ot.text_digest([2]))
    assert result.status is ot.VerificationStatus.REPLAY
    assert result.candidate == claim
    assert service.spent[(0, 13)] == first_digest


def test_service_wrong_tag_returns_not_verified(
    epoch0_keys: tuple[bytes, bytes],
) -> None:
    sk, _ = epoch0_keys
    tag = ot.token_tag(sk, ORG, 0, 14)
    service = _service(epoch0_keys)
    claim = ot.TokenCandidate(0, 14, tag ^ 1)
    result = service.verify([claim], ot.text_digest([1]))
    assert result == ot.VerificationResult(
        ot.VerificationStatus.NOT_VERIFIED, None, 1
    )
    assert not service.spent


def test_service_random_tags_never_accepted(
    epoch0_keys: tuple[bytes, bytes],
) -> None:
    rng = np.random.default_rng(3)
    service = _service(epoch0_keys)
    claims = [
        ot.TokenCandidate(0, int(i), int(t))
        for i, t in zip(
            rng.integers(0, 2**24, 64),
            rng.integers(0, 2**32, 64),
            strict=True,
        )
    ]
    result = service.verify(claims, ot.text_digest([9]))
    assert result.status is ot.VerificationStatus.NOT_VERIFIED
    assert result.n_checked == 64


def test_service_first_valid_claim_wins_and_counts_checks(
    epoch0_keys: tuple[bytes, bytes],
) -> None:
    sk, _ = epoch0_keys
    tag = ot.token_tag(sk, ORG, 0, 15)
    service = _service(epoch0_keys)
    claims = [
        ot.TokenCandidate(0, 16, 0),
        ot.TokenCandidate(0, 15, tag),
        ot.TokenCandidate(0, 15, tag ^ 1),
    ]
    result = service.verify(claims, ot.text_digest([1]))
    assert result.status is ot.VerificationStatus.MEMBER
    assert result.candidate == claims[1]
    assert result.n_checked == 2


def test_service_unknown_epoch_is_skipped(
    epoch0_keys: tuple[bytes, bytes],
) -> None:
    other_sk, _ = ot.issuer_key_pair(ORG_ROOT, ORG, 5)
    tag = ot.token_tag(other_sk, ORG, 5, 17)
    service = _service(epoch0_keys)
    result = service.verify(
        [ot.TokenCandidate(5, 17, tag)], ot.text_digest([1])
    )
    assert result == ot.VerificationResult(
        ot.VerificationStatus.NOT_VERIFIED, None, 0
    )


def test_service_other_org_token_not_verified(
    epoch0_keys: tuple[bytes, bytes],
) -> None:
    ext_sk, ext_pk = ot.issuer_key_pair(bytes(32), b"external", 0)
    token = ot.issue_token(ext_sk, ext_pk, b"external", 0, token_id=18)
    service = _service(epoch0_keys)
    claim = ot.TokenCandidate(0, token.token_id, token.tag)
    result = service.verify([claim], ot.text_digest([1]))
    assert result.status is ot.VerificationStatus.NOT_VERIFIED


def test_service_too_many_candidates_raises(
    epoch0_keys: tuple[bytes, bytes],
) -> None:
    service = _service(epoch0_keys)
    claims = [ot.TokenCandidate(0, i, 0) for i in range(65)]
    with pytest.raises(ValueError):
        service.verify(claims, ot.text_digest([1]))


def test_service_two_epochs_limit_counts_payloads_times_epochs(
    epoch0_keys: tuple[bytes, bytes],
) -> None:
    sk1, _ = ot.issuer_key_pair(ORG_ROOT, ORG, 1)
    service = ot.VerificationService(ORG, {0: epoch0_keys[0], 1: sk1})
    rng = np.random.default_rng(5)
    tables = rng.normal(size=(4, 1 << 14))
    digest = ot.text_digest([1])
    claims = ot.token_candidates(ot.list_decode(tables, 32), [1, 0])
    result = service.verify(claims, digest)
    assert result.status is ot.VerificationStatus.NOT_VERIFIED
    assert result.n_checked == 64
    too_many = ot.token_candidates(ot.list_decode(tables, 33), [1, 0])
    with pytest.raises(ValueError):
        service.verify(too_many, digest)


def test_service_bad_digest_or_keys_raise(
    epoch0_keys: tuple[bytes, bytes],
) -> None:
    service = _service(epoch0_keys)
    with pytest.raises(ValueError):
        service.verify([], b"short")
    with pytest.raises(ValueError):
        ot.VerificationService(ORG, {})
    with pytest.raises(ValueError):
        ot.VerificationService(ORG, {0: bytes(32)})
    with pytest.raises(ValueError):
        ot.TokenCandidate(0, 1 << 24, 0)


def test_end_to_end_issue_embed_decode_verify(
    epoch0_keys: tuple[bytes, bytes],
) -> None:
    sk, pk = epoch0_keys
    token = ot.issue_token(sk, pk, ORG, 0, token_id=0x0BEEF0)
    tables = _planted_tables(token.payload, seed=4, bump=8.0)
    decoded = ot.list_decode(tables, ot.MAX_CANDIDATES)
    claims = ot.token_candidates(decoded, [0])
    service = _service(epoch0_keys)
    result = service.verify(claims, ot.text_digest([10, 20, 30]))
    assert result.status is ot.VerificationStatus.MEMBER
    assert result.candidate == ot.TokenCandidate(0, 0x0BEEF0, token.tag)
