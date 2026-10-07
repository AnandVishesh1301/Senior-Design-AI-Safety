"""PPW key hierarchy: BLAKE2b KDF, key rings and experiment key sets (§3.1-3.2).

Experiment key sets (experiments notes §4.2) are derived, never stored:
`root_i = kdf(master_seed, "keyset", u32le(i))`; from it the general key
`K_A = kdf(root_i, "A")`, org roots `kdf(root_i, "org", org)` for orgs R and
X, and owner private masters `kdf(root_i, "owner", role)` for the recipient
and colleague (org R) and the external owner (org X). [novel]
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from enum import StrEnum
from types import MappingProxyType

KEY_BYTES = 32
_KDF_PERSON = b"ppw1.kdf"


class Role(StrEnum):
    """Owner roles of one experiment key set."""

    RECIPIENT = "recipient"
    COLLEAGUE = "colleague"
    EXTERNAL = "external"


class OrgMode(StrEnum):
    """How a sender keys its O slots (§4.4, §8)."""

    SHARED = "shared"
    MEMBER = "member"
    TOKEN = "token"


ROLE_ORG = MappingProxyType(
    {Role.RECIPIENT: "R", Role.COLLEAGUE: "R", Role.EXTERNAL: "X"}
)


def check_key(key: bytes, name: str = "key") -> None:
    """Raise unless `key` is a 32-byte `bytes` secret."""
    if not isinstance(key, bytes) or len(key) != KEY_BYTES:
        raise ValueError(f"{name} must be {KEY_BYTES} bytes")


def kdf(key: bytes, label: bytes, info: bytes = b"") -> bytes:
    """Derive a 32-byte subkey with keyed BLAKE2b (§3.2).

    Data is `u16le(len(label)) || label || u16le(len(info)) || info` with
    personalization `ppw1.kdf`.

    Args:
        key: 32-byte parent secret.
        label: Purpose label (< 2^16 bytes).
        info: Context bytes (< 2^16 bytes).

    Returns:
        The 32-byte subkey.
    """
    check_key(key)
    if not isinstance(label, bytes) or not isinstance(info, bytes):
        raise TypeError("label and info must be bytes")
    if len(label) >= 2**16 or len(info) >= 2**16:
        raise ValueError("label and info must be shorter than 2^16 bytes")
    data = (
        len(label).to_bytes(2, "little")
        + label
        + len(info).to_bytes(2, "little")
        + info
    )
    return hashlib.blake2b(
        data, key=key, digest_size=KEY_BYTES, person=_KDF_PERSON
    ).digest()


def _u32(n: int, name: str) -> bytes:
    if not isinstance(n, int) or not 0 <= n < 2**32:
        raise ValueError(f"{name}={n!r} must be an int in [0, 2^32)")
    return n.to_bytes(4, "little")


def _u64(n: int, name: str) -> bytes:
    if not isinstance(n, int) or not 0 <= n < 2**64:
        raise ValueError(f"{name}={n!r} must be an int in [0, 2^64)")
    return n.to_bytes(8, "little")


def org_epoch_key(org_root: bytes, epoch: int) -> bytes:
    """Return the shared-mode epoch key `K_O^e`."""
    return kdf(org_root, b"epoch", _u32(epoch, "epoch"))


def org_member_key(org_root: bytes, member: int, epoch: int) -> bytes:
    """Return the member-service key `K_m^e = KDF(K_O, m, e)`."""
    return kdf(
        org_root, b"member", _u64(member, "member") + _u32(epoch, "epoch")
    )


def org_carrier_key(org_root: bytes, epoch: int) -> bytes:
    """Return the token-mode carrier key `K_Oc^e`."""
    return kdf(org_root, b"carrier", _u32(epoch, "epoch"))


def org_oprf_seed(org_root: bytes, epoch: int) -> bytes:
    """Return the seed for the epoch's RFC 9497 `DeriveKeyPair`. [novel]"""
    return kdf(org_root, b"oprf", _u32(epoch, "epoch"))


@dataclass(frozen=True, repr=False)
class KeyRing:
    """The keys one sampler (or the owner's verifier) uses.

    Attributes:
        K_A: Shared general key.
        K_L: Public layer key, `kdf(K_A, "layer")`.
        K_O: O-slot key (epoch, member or carrier key); None without an org.
        K_P_race: Private race key.
        K_P_chunk: Private chunk-assignment key.
        K_P_base: Codeword base key.
        K_P_mask: Codeword nonce-mask key.
        K_R: Address permutation key.
        org_mode: How `K_O` is used; None iff `K_O` is None.
    """

    K_A: bytes
    K_L: bytes
    K_O: bytes | None
    K_P_race: bytes
    K_P_chunk: bytes
    K_P_base: bytes
    K_P_mask: bytes
    K_R: bytes
    org_mode: OrgMode | None = None

    def __post_init__(self) -> None:
        private = ("K_P_race", "K_P_chunk", "K_P_base", "K_P_mask", "K_R")
        for name in ("K_A", "K_L", *private):
            check_key(getattr(self, name), name)
        if (self.K_O is None) != (self.org_mode is None):
            raise ValueError("K_O and org_mode must both be set or both None")
        if self.K_O is not None:
            check_key(self.K_O, "K_O")
            object.__setattr__(self, "org_mode", OrgMode(self.org_mode))


def derive_keyring(
    K_A: bytes,
    K_priv: bytes,
    K_O: bytes | None = None,
    org_mode: OrgMode = OrgMode.SHARED,
) -> KeyRing:
    """Derive a key ring from the general key and an owner master (§3.1).

    Args:
        K_A: Shared general key.
        K_priv: Owner private master; private keys are
            `kdf(K_priv, "P-race" | "P-chunk" | "P-base" | "P-mask" |
            "P-perm")`.
        K_O: O-slot key for `org_mode`, or None.
        org_mode: Mode of `K_O` (ignored when `K_O` is None).

    Returns:
        The key ring.
    """
    check_key(K_priv, "K_priv")
    return KeyRing(
        K_A=K_A,
        K_L=kdf(K_A, b"layer"),
        K_O=K_O,
        K_P_race=kdf(K_priv, b"P-race"),
        K_P_chunk=kdf(K_priv, b"P-chunk"),
        K_P_base=kdf(K_priv, b"P-base"),
        K_P_mask=kdf(K_priv, b"P-mask"),
        K_R=kdf(K_priv, b"P-perm"),
        org_mode=None if K_O is None else org_mode,
    )


def keyset_root(master_seed: bytes, index: int) -> bytes:
    """Return the root secret of experiment key set `index`."""
    return kdf(master_seed, b"keyset", _u32(index, "index"))


def keyset_general_key(master_seed: bytes, index: int) -> bytes:
    """Return key set `index`'s shared general key `K_A`."""
    return kdf(keyset_root(master_seed, index), b"A")


def keyset_org_root(master_seed: bytes, index: int, org: str) -> bytes:
    """Return key set `index`'s root key `K_O^root` of org `org`."""
    if org not in set(ROLE_ORG.values()):
        raise ValueError(f"unknown org {org!r}")
    return kdf(keyset_root(master_seed, index), b"org", org.encode())


def keyset_owner_key(master_seed: bytes, index: int, role: Role) -> bytes:
    """Return key set `index`'s private master `K_priv` of `role`."""
    role = Role(role)
    return kdf(keyset_root(master_seed, index), b"owner", role.value.encode())


def keyset_keyring(
    master_seed: bytes,
    index: int,
    role: Role,
    org_mode: OrgMode = OrgMode.SHARED,
    epoch: int = 0,
    member: int | None = None,
) -> KeyRing:
    """Return the sampler key ring of `role` in experiment key set `index`.

    Args:
        master_seed: 32-byte experiment master secret.
        index: Key set index (trial i uses `i mod n_keysets`).
        role: Owner role; fixes the org (R or X).
        org_mode: How the role keys its O slots.
        epoch: Org epoch.
        member: Member id; required iff `org_mode` is MEMBER.

    Returns:
        The key ring.
    """
    role, org_mode = Role(role), OrgMode(org_mode)
    if (member is None) == (org_mode is OrgMode.MEMBER):
        raise ValueError("member is required iff org_mode is MEMBER")
    org_root = keyset_org_root(master_seed, index, ROLE_ORG[role])
    if org_mode is OrgMode.SHARED:
        k_o = org_epoch_key(org_root, epoch)
    elif org_mode is OrgMode.MEMBER:
        k_o = org_member_key(org_root, member, epoch)
    else:
        k_o = org_carrier_key(org_root, epoch)
    return derive_keyring(
        keyset_general_key(master_seed, index),
        keyset_owner_key(master_seed, index, role),
        k_o,
        org_mode,
    )
