"""Key Manager: holds the three layer keys and derives private codewords.

The private codeword for run address a and nonce n is
base(a) XOR mask(n), a 48-bit word split into three 16-bit chunks. Only the
Key Manager computes base and mask, so the Registry stores chunk values but
never the private key.
"""

import dataclasses
import json
import os
import pathlib
import secrets

import numpy as np

from ppw import prf

KEY_BYTES = 32
_WORD_BITS = prf.NUM_CHUNKS * prf.CHUNK_BITS
_CHUNK_MASK = (1 << prf.CHUNK_BITS) - 1


def split_word(word: int) -> tuple[int, ...]:
    """Splits a 48-bit word into its chunks, most significant first."""
    return tuple(
        (word >> (prf.CHUNK_BITS * (prf.NUM_CHUNKS - 1 - j))) & _CHUNK_MASK
        for j in range(prf.NUM_CHUNKS)
    )


@dataclasses.dataclass(frozen=True)
class KeyRing:
    """The keys one owner holds.

    Attributes:
        general_key: Shared by every agent using the system. Assigns layers and
            carries the general "an agent wrote this" signal.
        org_key: Shared by members of one organization.
        private_key: Held only by the owner of a Provenance Registry.
    """

    general_key: bytes
    org_key: bytes
    private_key: bytes

    def __post_init__(self) -> None:
        for name in ("general_key", "org_key", "private_key"):
            if len(getattr(self, name)) < 16:
                raise ValueError(f"{name} must be at least 16 bytes")

    @classmethod
    def generate(
        cls,
        general_key: bytes | None = None,
        org_key: bytes | None = None,
    ) -> "KeyRing":
        """Makes a fresh private key, reusing shared keys when given."""
        return cls(
            general_key=general_key or secrets.token_bytes(KEY_BYTES),
            org_key=org_key or secrets.token_bytes(KEY_BYTES),
            private_key=secrets.token_bytes(KEY_BYTES),
        )

    def save(self, path: str | os.PathLike[str]) -> None:
        """Writes the keys to a local key file readable only by the owner."""
        path = pathlib.Path(path)
        data = {k: v.hex() for k, v in dataclasses.asdict(self).items()}
        path.write_text(json.dumps(data))
        path.chmod(0o600)

    @classmethod
    def load(cls, path: str | os.PathLike[str]) -> "KeyRing":
        """Reads keys written by save."""
        data = json.loads(pathlib.Path(path).read_text())
        return cls(**{k: bytes.fromhex(v) for k, v in data.items()})

    def base_word(self, hidden_run_id: int) -> int:
        """Returns the keyed 48-bit base word for a run address."""
        if not 0 <= hidden_run_id < 2**32:
            raise ValueError("hidden_run_id must be an unsigned 32-bit int")
        data = hidden_run_id.to_bytes(4, "little")
        word = prf.keyed_u64(self.private_key, b"base", data)
        return word & ((1 << _WORD_BITS) - 1)

    def mask_word(self, nonce: int) -> int:
        """Returns the keyed 48-bit mask for a message nonce."""
        if not 0 <= nonce < 2**prf.NONCE_BITS:
            raise ValueError("nonce out of range")
        word = prf.keyed_u64(self.private_key, b"mask", bytes([nonce]))
        return word & ((1 << _WORD_BITS) - 1)

    def base_chunks(self, hidden_run_id: int) -> tuple[int, ...]:
        """Chunks of the base word, as stored in the Registry."""
        return split_word(self.base_word(hidden_run_id))

    def codeword(self, hidden_run_id: int, nonce: int) -> tuple[int, ...]:
        """The chunks a message with this run and nonce carries."""
        word = self.base_word(hidden_run_id) ^ self.mask_word(nonce)
        return split_word(word)

    def mask_table(self) -> np.ndarray:
        """All nonce masks as a (256, NUM_CHUNKS) uint16 array."""
        return np.array(
            [split_word(self.mask_word(n))
             for n in range(2**prf.NONCE_BITS)],
            dtype=np.uint16,
        )
