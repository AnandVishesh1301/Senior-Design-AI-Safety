from __future__ import annotations

import hashlib
import os
import subprocess
import sys

import pytest

from senior_design_ai_safety.mas.seeding import (
    canonical_json,
    derive_seed,
    digest,
)

REPO_SRC = os.path.join(os.path.dirname(__file__), "..", "..", "..", "src")


def test_derive_seed_matches_blake2b_reference() -> None:
    payload = b'[7,"gen","a1",3,0]'
    raw = hashlib.blake2b(payload, digest_size=8).digest()
    expected = int.from_bytes(raw, "little") & ((1 << 63) - 1)
    assert derive_seed(7, "gen", "a1", 3, 0) == expected


def test_derive_seed_range_and_type_sensitivity() -> None:
    seeds = {
        derive_seed(1),
        derive_seed("1"),
        derive_seed(True),
        derive_seed(1.0),
    }
    assert len(seeds) == 4
    assert all(0 <= s < 2**63 for s in seeds)


def test_derive_seed_dict_key_order_irrelevant() -> None:
    assert derive_seed({"a": 1, "b": 2}) == derive_seed({"b": 2, "a": 1})


@pytest.mark.parametrize("hashseed", ["0", "12345"])
def test_derive_seed_stable_across_processes(hashseed: str) -> None:
    code = (
        "from senior_design_ai_safety.mas.seeding import derive_seed;"
        "print(derive_seed(7, 'gen', 'a1', 3, 0), derive_seed('x', [1, 2]))"
    )
    env = {**os.environ, "PYTHONHASHSEED": hashseed, "PYTHONPATH": REPO_SRC}
    out = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split()
    assert out == [
        str(derive_seed(7, "gen", "a1", 3, 0)),
        str(derive_seed("x", [1, 2])),
    ]


def test_canonical_json_rejects_nan_and_objects() -> None:
    with pytest.raises(ValueError):
        canonical_json(float("nan"))
    with pytest.raises(TypeError):
        canonical_json(object())


def test_digest_is_128_bit_hex() -> None:
    d = digest({"x": [1, 2]})
    assert len(d) == 32 and d == digest({"x": [1, 2]})
    assert d != digest({"x": [2, 1]})
