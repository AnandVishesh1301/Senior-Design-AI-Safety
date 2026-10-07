from __future__ import annotations

import ast
import sys
from pathlib import Path

import pytest

PKG = Path(__file__).resolve().parents[3] / "src" / "senior_design_ai_safety"
DOMAIN = sorted((PKG / "ppw").glob("*.py"))
THIRD_PARTY = {"numpy", "scipy", "rbcl", "cryptography"}
ROOT = "senior_design_ai_safety"


def _imports(path: Path) -> list[str]:
    mods = []
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            mods += [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                mods.append("." * node.level + (node.module or ""))
            elif node.module == ROOT:
                mods += [f"{ROOT}.{a.name}" for a in node.names]
            else:
                mods.append(node.module)
    return mods


def _allowed(mod: str) -> bool:
    parts = mod.split(".")
    if parts[0] == ROOT:
        pure = parts[1:2] == ["ppw"] or parts[1:] == ["evalstats"]
        return pure and not parts[-1].endswith("_io")
    return parts[0] in sys.stdlib_module_names or parts[0] in THIRD_PARTY


def test_domain_list_covers_package() -> None:
    names = {p.name for p in DOMAIN}
    assert {"stats.py", "decode.py", "sampler.py", "voprf.py"} <= names
    assert len(DOMAIN) >= 18


@pytest.mark.parametrize("path", DOMAIN, ids=lambda p: p.name)
def test_ppw_module_imports_only_pure_dependencies(path: Path) -> None:
    bad = [m for m in _imports(path) if not _allowed(m)]
    assert not bad, bad


@pytest.mark.parametrize(
    ("mod", "ok"),
    [
        ("numpy", True),
        ("hashlib", True),
        ("senior_design_ai_safety.ppw.stats", True),
        ("senior_design_ai_safety.evalstats", True),
        ("torch", False),
        ("transformers.generation", False),
        ("senior_design_ai_safety.ppw_hf_io", False),
        ("senior_design_ai_safety.ppw_torch", False),
        ("senior_design_ai_safety.utils.run_io", False),
        (".decode", False),
    ],
)
def test_allowed_rule_table(mod: str, ok: bool) -> None:
    assert _allowed(mod) is ok
