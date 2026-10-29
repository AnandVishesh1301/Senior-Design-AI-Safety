"""Server-side PPW keyring file: derived keys per key set, mode 0600.

A vLLM server with `ppw_vllm.PPWLogitsProcessor` reads this file at start
(path in env `PPW_KEYRING_PATH`); requests name a key set by its integer
handle in `vllm_xargs` and never carry key material. The file holds, per
key set, the hex-encoded derived keys of the sender's key ring, the size N
of the sender's synthetic record DB (`codeword.synthetic_addresses`), and
how the keys were derived (key-set index, role, org mode, epoch, member,
sha256 of the master seed; never the seed itself). It is a secret: write
it to node-local or job scratch storage, never to `~/labdata` or the repo,
and record only its sha256 in manifests. [novel]
"""

from __future__ import annotations

import hashlib
import json
import os
import stat
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any

from senior_design_ai_safety.ppw.keys import (
    KEY_BYTES,
    KeyRing,
    OrgMode,
    Role,
    check_key,
    keyset_keyring,
)
from senior_design_ai_safety.ppw.params import ADDRESS_BITS
from senior_design_ai_safety.utils.run_io import atomic_write_json, sha256_file

KEYRING_ENV = "PPW_KEYRING_PATH"
FORMAT = "ppw-keyring/1"
KEY_FIELDS = (
    "K_A",
    "K_L",
    "K_O",
    "K_P_race",
    "K_P_chunk",
    "K_P_base",
    "K_P_mask",
    "K_R",
)
ORG_MODES = (OrgMode.SHARED, OrgMode.MEMBER)
_ENTRY_FIELDS = frozenset(
    {"handle", "n_records", "org_mode", "keys", "derivation"}
)


@dataclass(frozen=True, repr=False)
class KeysetEntry:
    """One key set a PPW server can embed with.

    Attributes:
        handle: Integer handle requests use (`ppw_keyset`).
        keyring: The sender's key ring.
        n_records: Size N of the sender's synthetic record DB; requests
            name records `0..N-1`.
        derivation: How the keys were derived (no secrets).
    """

    handle: int
    keyring: KeyRing
    n_records: int
    derivation: Mapping[str, Any]

    def __post_init__(self) -> None:
        for name, value, lo, hi in (
            ("handle", self.handle, 0, 2**32 - 1),
            ("n_records", self.n_records, 1, 2**ADDRESS_BITS),
        ):
            if not isinstance(value, int) or isinstance(value, bool):
                raise TypeError(f"{name} must be an int, got {value!r}")
            if not lo <= value <= hi:
                raise ValueError(f"{name}={value} outside [{lo}, {hi}]")
        if self.keyring.org_mode not in (None, *ORG_MODES):
            raise ValueError(
                f"org mode {self.keyring.org_mode} needs a per-message "
                "payload; keyring files support shared and member modes"
            )
        object.__setattr__(
            self, "derivation", MappingProxyType(dict(self.derivation))
        )


def derive_entries(
    master_seed: bytes,
    indices: Sequence[int],
    role: Role,
    n_records: int,
    org_mode: OrgMode = OrgMode.SHARED,
    epoch: int = 0,
    member: int | None = None,
) -> tuple[KeysetEntry, ...]:
    """Derive key-set entries with `keys.keyset_keyring` (handle = index).

    Args:
        master_seed: 32-byte experiment master secret.
        indices: Key-set indices.
        role: Sender role in every key set.
        n_records: Record DB size N of every key set.
        org_mode: SHARED or MEMBER.
        epoch: Org epoch.
        member: Member id (MEMBER only).

    Returns:
        One entry per index, in order.
    """
    check_key(master_seed, "master_seed")
    role, org_mode = Role(role), OrgMode(org_mode)
    if org_mode not in ORG_MODES:
        raise ValueError(f"org mode {org_mode} is not supported")
    seed_sha = hashlib.sha256(master_seed).hexdigest()
    return tuple(
        KeysetEntry(
            handle=i,
            keyring=keyset_keyring(
                master_seed, i, role, org_mode, epoch, member
            ),
            n_records=n_records,
            derivation={
                "keyset": i,
                "role": role.value,
                "org_mode": org_mode.value,
                "epoch": epoch,
                "member": member,
                "master_seed_sha256": seed_sha,
            },
        )
        for i in indices
    )


def _encode(entry: KeysetEntry) -> dict[str, Any]:
    ring = entry.keyring
    keys = {}
    for name in KEY_FIELDS:
        value = getattr(ring, name)
        keys[name] = None if value is None else value.hex()
    return {
        "handle": entry.handle,
        "n_records": entry.n_records,
        "org_mode": None if ring.org_mode is None else ring.org_mode.value,
        "keys": keys,
        "derivation": dict(entry.derivation),
    }


def write_keyring(path: Path, entries: Sequence[KeysetEntry]) -> str:
    """Write a keyring file atomically with mode 0600.

    Args:
        path: Destination (node-local or job scratch, never NFS results).
        entries: Key sets with unique handles.

    Returns:
        The file's sha256 (for manifests and `run_identity`).
    """
    if not entries:
        raise ValueError("no key sets")
    handles = [e.handle for e in entries]
    if len(set(handles)) != len(handles):
        raise ValueError(f"duplicate handles in {handles}")
    atomic_write_json(
        path, {"format": FORMAT, "keysets": [_encode(e) for e in entries]}
    )
    os.chmod(path, 0o600)
    return sha256_file(path)


def _key(raw: Any, name: str, handle: Any) -> bytes | None:
    if raw is None and name == "K_O":
        return None
    if not isinstance(raw, str) or len(raw) != 2 * KEY_BYTES:
        raise ValueError(f"key set {handle}: {name} must be 64 hex chars")
    return bytes.fromhex(raw)


def _decode(raw: Any) -> KeysetEntry:
    if not isinstance(raw, Mapping) or set(raw) != _ENTRY_FIELDS:
        got = set(raw) if isinstance(raw, Mapping) else set()
        raise ValueError(
            f"keyring entry fields differ by {sorted(got ^ _ENTRY_FIELDS)}"
        )
    handle, keys = raw["handle"], raw["keys"]
    if not isinstance(keys, Mapping) or set(keys) != set(KEY_FIELDS):
        raise ValueError(f"key set {handle}: keys must be {KEY_FIELDS}")
    mode = raw["org_mode"]
    ring = KeyRing(
        **{name: _key(keys[name], name, handle) for name in KEY_FIELDS},
        org_mode=None if mode is None else OrgMode(mode),
    )
    if not isinstance(raw["derivation"], Mapping):
        raise ValueError(f"key set {handle}: derivation must be a mapping")
    return KeysetEntry(handle, ring, raw["n_records"], raw["derivation"])


def read_keyring(path: Path) -> dict[int, KeysetEntry]:
    """Read and validate a keyring file.

    Args:
        path: Keyring file written by `write_keyring`.

    Returns:
        Entries by handle.

    Raises:
        PermissionError: If group or others can access the file.
        ValueError: If the content does not match the format.
    """
    mode = stat.S_IMODE(path.stat().st_mode)
    if mode & 0o077:
        raise PermissionError(f"{path} has mode {mode:o}; keyrings need 0600")
    data = json.loads(path.read_text())
    if not isinstance(data, Mapping) or data.get("format") != FORMAT:
        raise ValueError(f"{path} is not a {FORMAT} file")
    entries = [_decode(e) for e in data.get("keysets") or ()]
    if not entries:
        raise ValueError(f"{path} holds no key sets")
    out = {e.handle: e for e in entries}
    if len(out) != len(entries):
        raise ValueError(f"{path} has duplicate handles")
    return out


def keyring_path() -> Path | None:
    """Return the keyring path in `PPW_KEYRING_PATH`, or None when unset."""
    raw = os.environ.get(KEYRING_ENV, "").strip()
    return Path(raw) if raw else None
