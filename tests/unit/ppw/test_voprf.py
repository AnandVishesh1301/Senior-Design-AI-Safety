from __future__ import annotations

import pytest

from senior_design_ai_safety.ppw import voprf

h = bytes.fromhex

# RFC 9380 Appendix K.3, expand_message_xmd(SHA-512), copied from the RFC.
XMD_DST = b"QUUX-V01-CS02-with-expander-SHA512-256"
XMD_VECTORS = [
    (
        b"",
        0x20,
        "6b9a7312411d92f921c6f68ca0b6380730a1a4d982c507211a90964c394179ba",
    ),
    (
        b"abc",
        0x20,
        "0da749f12fbe5483eb066a5f595055679b976e93abe9be6f0f6318bce7aca8dc",
    ),
    (
        b"abcdef0123456789",
        0x20,
        "087e45a86e2939ee8b91100af1583c4938e0f5fc6c9db4b107b83346bc967f58",
    ),
    (
        b"q128_" + b"q" * 128,
        0x20,
        "7336234ee9983902440f6bc35b348352013becd88938d2afec44311caf8356b3",
    ),
    (
        b"a512_" + b"a" * 512,
        0x20,
        "57b5f7e766d5be68a6bfe1768e3c2b7f1228b3e4b3134956dd73a59b954c66f4",
    ),
    (
        b"",
        0x80,
        "41b037d1734a5f8df225dd8c7de38f851efdb45c372887be655212d07251b921"
        "b052b62eaed99b46f72f2ef4cc96bfaf254ebbbec091e1a3b9e4fb5e5b619d2e"
        "0c5414800a1d882b62bb5cd1778f098b8eb6cb399d5d9d18f5d5842cf5d13d7e"
        "b00a7cff859b605da678b318bd0e65ebff70bec88c753b159a805d2c89c55961",
    ),
    (
        b"abc",
        0x80,
        "7f1dddd13c08b543f2e2037b14cefb255b44c83cc397c1786d975653e36a6b11"
        "bdd7732d8b38adb4a0edc26a0cef4bb45217135456e58fbca1703cd6032cb134"
        "7ee720b87972d63fbf232587043ed2901bce7f22610c0419751c065922b48843"
        "1851041310ad659e4b23520e1772ab29dcdeb2002222a363f0c2b1c972b3efe1",
    ),
    (
        b"abcdef0123456789",
        0x80,
        "3f721f208e6199fe903545abc26c837ce59ac6fa45733f1baaf0222f8b7acb04"
        "24814fcb5eecf6c1d38f06e9d0a6ccfbf85ae612ab8735dfdf9ce84c372a77c8"
        "f9e1c1e952c3a61b7567dd0693016af51d2745822663d0c2367e3f4f0bed827f"
        "eecc2aaf98c949b5ed0d35c3f1023d64ad1407924288d366ea159f46287e61ac",
    ),
    (
        b"q128_" + b"q" * 128,
        0x80,
        "b799b045a58c8d2b4334cf54b78260b45eec544f9f2fb5bd12fb603eaee70db7"
        "317bf807c406e26373922b7b8920fa29142703dd52bdf280084fb7ef69da78af"
        "df80b3586395b433dc66cde048a258e476a561e9deba7060af40adf30c64249c"
        "a7ddea79806ee5beb9a1422949471d267b21bc88e688e4014087a0b592b695ed",
    ),
    (
        b"a512_" + b"a" * 512,
        0x80,
        "05b0bfef265dcee87654372777b7c44177e2ae4c13a27f103340d9cd11c86cb2"
        "426ffcad5bd964080c2aee97f03be1ca18e30a1f14e27bc11ebbd650f305269c"
        "c9fb1db08bf90bfc79b42a952b46daf810359e7bc36452684784a64952c343c5"
        "2e5124cd1f71d474d5197fefc571a92929c9084ffe1112cf5eea5192ebff330b",
    ),
]

# RFC 9497 Appendix A.1 (ristretto255-SHA512), copied from the RFC.
SEED = h("a3a3a3a3a3a3a3a3a3a3a3a3a3a3a3a3a3a3a3a3a3a3a3a3a3a3a3a3a3a3a3a3")
KEY_INFO = h("74657374206b6579")
BLIND_1 = h("64d37aed22a27f5191de1c1d69fadb899d8862b58eb4220029e036ec4c1f6706")
INPUT_1 = h("00")
INPUT_2 = h("5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a")

OPRF_SK = h("5ebcea5ee37023ccb9fc2d2019f9d7737be85591ae8652ffa9ef0f4d37063b0e")
OPRF_VECTORS = [
    (
        INPUT_1,
        "609a0ae68c15a3cf6903766461307e5c8bb2f95e7e6550e1ffa2dc99e412803c",
        "7ec6578ae5120958eb2db1745758ff379e77cb64fe77b0b2d8cc917ea0869c7e",
        "527759c3d9366f277d8c6020418d96bb393ba2afb20ff90df23fb7708264e2f3"
        "ab9135e3bd69955851de4b1f9fe8a0973396719b7912ba9ee8aa7d0b5e24bcf6",
    ),
    (
        INPUT_2,
        "da27ef466870f5f15296299850aa088629945a17d1f5b7f5ff043f76b3c06418",
        "b4cbf5a4f1eeda5a63ce7b77c7d23f461db3fcab0dd28e4e17cecb5c90d02c25",
        "f4a74c9c592497375e796aa837e907b1a045d34306a749db9f34221f7e750cb4"
        "f2a6413a6bf6fa5e19ba6348eb673934a722a7ede2e7621306d18951e7cf2c73",
    ),
]

VOPRF_SK = h("e6f73f344b79b379f1a0dd37e07ff62e38d9f71345ce62ae3a9bc60b04ccd909")
VOPRF_PK = h("c803e2cc6b05fc15064549b5920659ca4a77b2cca6f04f6b357009335476ad4e")
PROOF_SCALAR_12 = h(
    "222a5e897cf59db8145db8d16e597e8facb80ae7d4e26d9881aa6f61d645fc0e"
)
VOPRF_VECTORS = [
    (
        INPUT_1,
        "863f330cc1a1259ed5a5998a23acfd37fb4351a793a5b3c090b642ddc439b945",
        "aa8fa048764d5623868679402ff6108d2521884fa138cd7f9c7669a9a014267e",
        "ddef93772692e535d1a53903db24367355cc2cc78de93b3be5a8ffcc6985dd06"
        "6d4346421d17bf5117a2a1ff0fcb2a759f58a539dfbe857a40bce4cf49ec600d",
        "b58cfbe118e0cb94d79b5fd6a6dafb98764dff49c14e1770b566e42402da1a7d"
        "a4d8527693914139caee5bd03903af43a491351d23b430948dd50cde10d32b3c",
    ),
    (
        INPUT_2,
        "cc0b2a350101881d8a4cba4c80241d74fb7dcbfde4a61fde2f91443c2bf9ef0c",
        "60a59a57208d48aca71e9e850d22674b611f752bed48b36f7a91b372bd7ad468",
        "401a0da6264f8cf45bb2f5264bc31e109155600babb3cd4e5af7d181a2c9dc0a"
        "67154fabf031fd936051dec80b0b6ae29c9503493dde7393b722eafdf5a50b02",
        "8a9a2f3c7f085b65933594309041fc1898d42d0858e59f90814ae90571a6df60"
        "356f4610bf816f27afdd84f47719e480906d27ecd994985890e5f539e7ea74b6",
    ),
]

# A.1.2.3, batch size 2.
BATCH_INPUTS = [INPUT_1, INPUT_2]
BATCH_BLINDS = [
    BLIND_1,
    h("222a5e897cf59db8145db8d16e597e8facb80ae7d4e26d9881aa6f61d645fc0e"),
]
BATCH_BLINDED = [
    h("863f330cc1a1259ed5a5998a23acfd37fb4351a793a5b3c090b642ddc439b945"),
    h("90a0145ea9da29254c3a56be4fe185465ebb3bf2a1801f7124bbbadac751e654"),
]
BATCH_EVALUATED = [
    h("aa8fa048764d5623868679402ff6108d2521884fa138cd7f9c7669a9a014267e"),
    h("cc5ac221950a49ceaa73c8db41b82c20372a4c8d63e5dded2db920b7eee36a2a"),
]
BATCH_PROOF = h(
    "cc203910175d786927eeb44ea847328047892ddf8590e723c37205cb74600b0a"
    "5ab5337c8eb4ceae0494c2cf89529dcf94572ed267473d567aeed6ab873dee08"
)
BATCH_PROOF_SCALAR = h(
    "419c4f4f5052c53c45f3da494d2b67b220d02118e0857cdbcf037f9ea84bbe0c"
)
BATCH_OUTPUTS = [
    h(
        "b58cfbe118e0cb94d79b5fd6a6dafb98764dff49c14e1770b566e42402da1a7d"
        "a4d8527693914139caee5bd03903af43a491351d23b430948dd50cde10d32b3c"
    ),
    h(
        "8a9a2f3c7f085b65933594309041fc1898d42d0858e59f90814ae90571a6df60"
        "356f4610bf816f27afdd84f47719e480906d27ecd994985890e5f539e7ea74b6"
    ),
]


def _flip_bit(data: bytes, index: int) -> bytes:
    out = bytearray(data)
    out[index] ^= 0x01
    return bytes(out)


@pytest.mark.parametrize(("msg", "length", "expected"), XMD_VECTORS)
def test_expand_message_xmd_rfc9380_k3_matches(
    msg: bytes, length: int, expected: str
) -> None:
    assert voprf.expand_message_xmd(msg, XMD_DST, length).hex() == expected


def test_expand_message_xmd_long_dst_raises() -> None:
    with pytest.raises(ValueError):
        voprf.expand_message_xmd(b"abc", b"x" * 256, 32)


def test_expand_message_xmd_too_long_output_raises() -> None:
    with pytest.raises(ValueError):
        voprf.expand_message_xmd(b"abc", XMD_DST, 255 * 64 + 1)


def test_context_string_modes_match_rfc9497_section_3_1() -> None:
    assert voprf.context_string(voprf.MODE_OPRF) == (
        b"OPRFV1-\x00-ristretto255-SHA512"
    )
    assert voprf.context_string(voprf.MODE_VOPRF) == (
        b"OPRFV1-\x01-ristretto255-SHA512"
    )


def test_context_string_poprf_mode_raises() -> None:
    with pytest.raises(ValueError):
        voprf.context_string(0x02)


def test_derive_key_pair_oprf_vector_matches() -> None:
    sk, pk = voprf.derive_key_pair(SEED, KEY_INFO, voprf.MODE_OPRF)
    assert sk == OPRF_SK
    assert pk == voprf.oprf_blind_evaluate(sk, voprf.GENERATOR)


def test_derive_key_pair_voprf_vector_matches() -> None:
    assert voprf.derive_key_pair(SEED, KEY_INFO) == (VOPRF_SK, VOPRF_PK)


def test_derive_key_pair_short_seed_raises() -> None:
    with pytest.raises(ValueError):
        voprf.derive_key_pair(SEED[:31], KEY_INFO)


@pytest.mark.parametrize(
    ("inp", "blinded", "evaluated", "output"), OPRF_VECTORS
)
def test_oprf_mode_rfc9497_a11_vectors_match(
    inp: bytes, blinded: str, evaluated: str, output: str
) -> None:
    r, blinded_el = voprf.blind(inp, voprf.MODE_OPRF, BLIND_1)
    assert r == BLIND_1
    assert blinded_el.hex() == blinded
    evaluated_el = voprf.oprf_blind_evaluate(OPRF_SK, blinded_el)
    assert evaluated_el.hex() == evaluated
    assert voprf.oprf_finalize(inp, r, evaluated_el).hex() == output
    assert voprf.evaluate(OPRF_SK, inp, voprf.MODE_OPRF).hex() == output


@pytest.mark.parametrize(
    ("inp", "blinded", "evaluated", "proof", "output"), VOPRF_VECTORS
)
def test_voprf_mode_rfc9497_a12_vectors_match(
    inp: bytes, blinded: str, evaluated: str, proof: str, output: str
) -> None:
    r, blinded_el = voprf.blind(inp, blind_scalar=BLIND_1)
    assert blinded_el.hex() == blinded
    evaluated_el, proof_bytes = voprf.blind_evaluate(
        VOPRF_SK, VOPRF_PK, blinded_el, PROOF_SCALAR_12
    )
    assert evaluated_el.hex() == evaluated
    assert proof_bytes.hex() == proof
    out = voprf.finalize(
        inp, r, evaluated_el, blinded_el, VOPRF_PK, proof_bytes
    )
    assert out.hex() == output
    assert voprf.evaluate(VOPRF_SK, inp).hex() == output


def test_voprf_batch_vector_a123_proof_and_outputs_match() -> None:
    for inp, r, blinded in zip(
        BATCH_INPUTS, BATCH_BLINDS, BATCH_BLINDED, strict=True
    ):
        assert voprf.blind(inp, blind_scalar=r)[1] == blinded
    evaluated = [voprf.oprf_blind_evaluate(VOPRF_SK, b) for b in BATCH_BLINDED]
    assert evaluated == BATCH_EVALUATED
    proof = voprf.generate_proof(
        VOPRF_SK,
        voprf.GENERATOR,
        VOPRF_PK,
        BATCH_BLINDED,
        BATCH_EVALUATED,
        BATCH_PROOF_SCALAR,
    )
    assert proof == BATCH_PROOF
    assert voprf.verify_proof(
        voprf.GENERATOR, VOPRF_PK, BATCH_BLINDED, BATCH_EVALUATED, proof
    )
    outputs = [
        voprf.oprf_finalize(inp, r, z)
        for inp, r, z in zip(
            BATCH_INPUTS, BATCH_BLINDS, BATCH_EVALUATED, strict=True
        )
    ]
    assert outputs == BATCH_OUTPUTS


def test_verify_proof_batch_swapped_elements_returns_false() -> None:
    swapped = [BATCH_EVALUATED[1], BATCH_EVALUATED[0]]
    assert not voprf.verify_proof(
        voprf.GENERATOR, VOPRF_PK, BATCH_BLINDED, swapped, BATCH_PROOF
    )


def test_voprf_random_blind_round_trip_equals_evaluate() -> None:
    inp = b"PPW1-orgtok round trip"
    r, blinded = voprf.blind(inp)
    evaluated, proof = voprf.blind_evaluate(VOPRF_SK, VOPRF_PK, blinded)
    out = voprf.finalize(inp, r, evaluated, blinded, VOPRF_PK, proof)
    assert out == voprf.evaluate(VOPRF_SK, inp)
    assert len(out) == voprf.OUTPUT_BYTES


def test_finalize_wrong_public_key_raises_verify_error() -> None:
    _, other_pk = voprf.derive_key_pair(bytes(32), b"other")
    r, blinded = voprf.blind(INPUT_1, blind_scalar=BLIND_1)
    evaluated, proof = voprf.blind_evaluate(VOPRF_SK, VOPRF_PK, blinded)
    with pytest.raises(voprf.VerifyError):
        voprf.finalize(INPUT_1, r, evaluated, blinded, other_pk, proof)


def test_finalize_key_substitution_raises_verify_error() -> None:
    other_sk, other_pk = voprf.derive_key_pair(bytes(32), b"other")
    r, blinded = voprf.blind(INPUT_1, blind_scalar=BLIND_1)
    evaluated, proof = voprf.blind_evaluate(other_sk, other_pk, blinded)
    with pytest.raises(voprf.VerifyError):
        voprf.finalize(INPUT_1, r, evaluated, blinded, VOPRF_PK, proof)


@pytest.mark.parametrize("index", [0, 32])
def test_finalize_tampered_proof_raises_verify_error(index: int) -> None:
    r, blinded = voprf.blind(INPUT_1, blind_scalar=BLIND_1)
    evaluated, proof = voprf.blind_evaluate(
        VOPRF_SK, VOPRF_PK, blinded, PROOF_SCALAR_12
    )
    tampered = _flip_bit(proof, index)
    with pytest.raises(voprf.VerifyError):
        voprf.finalize(INPUT_1, r, evaluated, blinded, VOPRF_PK, tampered)


def test_finalize_tampered_evaluated_element_raises_verify_error() -> None:
    r, blinded = voprf.blind(INPUT_1, blind_scalar=BLIND_1)
    _, proof = voprf.blind_evaluate(
        VOPRF_SK, VOPRF_PK, blinded, PROOF_SCALAR_12
    )
    forged = voprf.oprf_blind_evaluate(VOPRF_SK, voprf.GENERATOR)
    with pytest.raises(voprf.VerifyError):
        voprf.finalize(INPUT_1, r, forged, blinded, VOPRF_PK, proof)


def test_verify_proof_non_canonical_scalar_raises_deserialize_error() -> None:
    proof = bytes(32) + (voprf.GROUP_ORDER).to_bytes(32, "little")
    with pytest.raises(voprf.DeserializeError):
        voprf.verify_proof(
            voprf.GENERATOR,
            VOPRF_PK,
            [BATCH_BLINDED[0]],
            [BATCH_EVALUATED[0]],
            proof,
        )


@pytest.mark.parametrize(
    "element",
    [bytes(32), b"\xff" * 32, b"\x01" * 31],
    ids=["identity", "non-canonical", "short"],
)
def test_validate_element_invalid_raises(element: bytes) -> None:
    with pytest.raises(voprf.DeserializeError):
        voprf.validate_element(element)


def test_oprf_blind_evaluate_identity_raises() -> None:
    with pytest.raises(voprf.DeserializeError):
        voprf.oprf_blind_evaluate(VOPRF_SK, bytes(32))


def test_blind_evaluate_mismatched_public_key_raises() -> None:
    _, other_pk = voprf.derive_key_pair(bytes(32), b"other")
    with pytest.raises(ValueError):
        voprf.blind_evaluate(VOPRF_SK, other_pk, BATCH_BLINDED[0])


@pytest.mark.parametrize(
    "scalar",
    [bytes(32), voprf.GROUP_ORDER.to_bytes(32, "little")],
    ids=["zero", "unreduced"],
)
def test_blind_invalid_blind_scalar_raises(scalar: bytes) -> None:
    with pytest.raises(voprf.DeserializeError):
        voprf.blind(INPUT_1, blind_scalar=scalar)


def test_blind_input_over_limit_raises() -> None:
    with pytest.raises(ValueError):
        voprf.blind(b"\x00" * (voprf.MAX_INPUT_BYTES + 1))


def test_deserialize_scalar_order_minus_one_accepted() -> None:
    top = (voprf.GROUP_ORDER - 1).to_bytes(32, "little")
    assert voprf.deserialize_scalar(top) == voprf.GROUP_ORDER - 1


def test_hash_to_scalar_modes_differ() -> None:
    assert voprf.hash_to_scalar(b"x", voprf.MODE_OPRF) != (
        voprf.hash_to_scalar(b"x", voprf.MODE_VOPRF)
    )


def test_random_scalar_is_nonzero_and_reduced() -> None:
    for _ in range(32):
        value = voprf.deserialize_scalar(voprf.random_scalar())
        assert 0 < value < voprf.GROUP_ORDER
