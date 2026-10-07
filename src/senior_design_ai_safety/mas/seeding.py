"""Process-independent seeds and digests (BLAKE2b over canonical JSON).

Never uses Python `hash()`, which `PYTHONHASHSEED` randomizes per process.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

SEED_MASK = (1 << 63) - 1


def canonical_json(obj: Any) -> str:
    """Serialize JSON values deterministically (sorted keys, no spaces).

    Raises:
        TypeError: If `obj` holds a non-JSON value.
        ValueError: If `obj` holds NaN or infinity.
    """
    return json.dumps(
        obj,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def derive_seed(*parts: Any) -> int:
    """Return a seed in [0, 2**63) keyed by JSON-serializable parts.

    Fits the int64 `seed` field of vLLM chat requests.
    """
    digest = hashlib.blake2b(
        canonical_json(list(parts)).encode("utf-8"), digest_size=8
    ).digest()
    return int.from_bytes(digest, "little") & SEED_MASK


def digest(obj: Any) -> str:
    """Hex BLAKE2b-128 of the canonical JSON of `obj`."""
    return hashlib.blake2b(
        canonical_json(obj).encode("utf-8"), digest_size=16
    ).hexdigest()
