from __future__ import annotations

import hashlib
import json
import os
import stat
from pathlib import Path

import pytest

from senior_design_ai_safety.ppw import keys as K
from senior_design_ai_safety.ppw_keyfile_io import (
    FORMAT,
    KEY_FIELDS,
    KEYRING_ENV,
    KeysetEntry,
    derive_entries,
    keyring_path,
    read_keyring,
    write_keyring,
)

MASTER = bytes(range(32))


def _entries() -> tuple[KeysetEntry, ...]:
    return derive_entries(MASTER, [0, 3], K.Role.COLLEAGUE, 1000)


def test_derive_entries_match_keyset_keyring() -> None:
    e0, e3 = _entries()
    assert (e0.handle, e3.handle) == (0, 3)
    want = K.keyset_keyring(MASTER, 3, K.Role.COLLEAGUE)
    for name in KEY_FIELDS:
        assert getattr(e3.keyring, name) == getattr(want, name)
    assert e3.keyring.org_mode is K.OrgMode.SHARED
    assert e3.derivation["keyset"] == 3
    assert e3.derivation["role"] == "colleague"
    assert (
        e3.derivation["master_seed_sha256"]
        == hashlib.sha256(MASTER).hexdigest()
    )
    assert MASTER.hex() not in json.dumps(dict(e3.derivation))


def test_write_read_round_trip_mode_0600_and_sha(tmp_path: Path) -> None:
    path = tmp_path / "keys" / "ring.json"
    sha = write_keyring(path, _entries())
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert sha == hashlib.sha256(path.read_bytes()).hexdigest()
    got = read_keyring(path)
    assert sorted(got) == [0, 3]
    for want in _entries():
        e = got[want.handle]
        assert e.n_records == 1000
        assert dict(e.derivation) == dict(want.derivation)
        for name in KEY_FIELDS:
            assert getattr(e.keyring, name) == getattr(want.keyring, name)
        assert e.keyring.org_mode is want.keyring.org_mode


def test_read_rejects_group_readable_file(tmp_path: Path) -> None:
    path = tmp_path / "ring.json"
    write_keyring(path, _entries())
    os.chmod(path, 0o640)
    with pytest.raises(PermissionError):
        read_keyring(path)


def _rewrite(path: Path, edit) -> None:
    data = json.loads(path.read_text())
    edit(data)
    path.write_text(json.dumps(data))
    os.chmod(path, 0o600)


@pytest.mark.parametrize(
    "edit",
    [
        lambda d: d.update(format="other/1"),
        lambda d: d.update(keysets=[]),
        lambda d: d["keysets"][1].update(handle=0),
        lambda d: d["keysets"][0]["keys"].update(K_A="ab" * 31),
        lambda d: d["keysets"][0]["keys"].pop("K_R"),
        lambda d: d["keysets"][0].update(n_records=0),
        lambda d: d["keysets"][0].update(extra=1),
        lambda d: d["keysets"][0].update(org_mode="token"),
        lambda d: d["keysets"][0].update(org_mode=None),
    ],
)
def test_read_rejects_malformed_content(tmp_path: Path, edit) -> None:
    path = tmp_path / "ring.json"
    write_keyring(path, _entries())
    _rewrite(path, edit)
    with pytest.raises(ValueError):
        read_keyring(path)


def test_write_rejects_duplicate_handles(tmp_path: Path) -> None:
    e = _entries()[0]
    with pytest.raises(ValueError):
        write_keyring(tmp_path / "r.json", [e, e])


def test_derive_entries_rejects_token_mode() -> None:
    with pytest.raises(ValueError):
        derive_entries(MASTER, [0], K.Role.COLLEAGUE, 10, K.OrgMode.TOKEN)


def test_entry_repr_hides_keys() -> None:
    e = _entries()[0]
    assert e.keyring.K_A.hex() not in repr(e)


def test_keyring_path_from_env(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.delenv(KEYRING_ENV, raising=False)
    assert keyring_path() is None
    monkeypatch.setenv(KEYRING_ENV, "  ")
    assert keyring_path() is None
    monkeypatch.setenv(KEYRING_ENV, str(tmp_path / "r.json"))
    assert keyring_path() == tmp_path / "r.json"


def test_format_constant_is_written(tmp_path: Path) -> None:
    path = tmp_path / "r.json"
    write_keyring(path, _entries())
    assert json.loads(path.read_text())["format"] == FORMAT
