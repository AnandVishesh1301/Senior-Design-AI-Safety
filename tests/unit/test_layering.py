"""Every module not named `*_io.py` is pure, except a named allowlist."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[2] / "src" / "senior_design_ai_safety"
BANNED = {"torch", "transformers", "datasets", "peft", "trl", "vllm", "wandb"}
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
ALLOWED = {
    "config.py": "the only YAML reader",
    "ppw_torch.py": "tensor math",
    "ppw_vllm.py": "vLLM plugin entry point named in run configs",
    "probes/torch_probes.py": "tensor math",
    "utils/logging_setup.py": "log sink setup",
}
DOMAIN = sorted(
    p
    for p in SRC.rglob("*.py")
    if not p.stem.endswith("_io")
    and p.relative_to(SRC).as_posix() not in ALLOWED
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


def test_domain_modules_found() -> None:
    names = {p.relative_to(SRC).as_posix() for p in DOMAIN}
    assert {"serving.py", "evalstats.py", "ppw/sampler.py"} <= names
    assert len(names) > 50


def test_allowlist_names_impure_modules_only() -> None:
    assert all(impure_imports(SRC / name) for name in ALLOWED)


@pytest.mark.parametrize(
    "path", DOMAIN, ids=lambda p: p.relative_to(SRC).as_posix()
)
def test_domain_module_is_pure(path: Path) -> None:
    assert not impure_imports(path)
