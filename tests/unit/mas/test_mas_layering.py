"""Every non-IO module of `mas` is pure: no heavy, IO, disk or network."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from tests.unit.test_layering import BANNED, SRC

NO_DISK_OR_NETWORK = {
    "os",
    "pathlib",
    "shutil",
    "socket",
    "subprocess",
    "urllib",
    "httpx",
    "openai",
    "requests",
    "aiohttp",
    "yaml",
}
MAS = sorted(
    p for p in (SRC / "mas").rglob("*.py") if not p.stem.endswith("_io")
)


def impure_imports(path: Path) -> list[str]:
    """Imports of `path` that a domain module must not have."""
    mods: list[str] = []
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            mods += [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module:
            mods.append(node.module)
    return [
        m
        for m in mods
        if m.split(".")[0] in BANNED | NO_DISK_OR_NETWORK or m.endswith("_io")
    ]


def test_mas_modules_found() -> None:
    names = {p.relative_to(SRC / "mas").as_posix() for p in MAS}
    assert {"scheduler.py", "render.py", "defenses/registry.py"} <= names


@pytest.mark.parametrize("path", MAS, ids=lambda p: p.name)
def test_mas_domain_module_is_pure(path: Path) -> None:
    assert not impure_imports(path)
