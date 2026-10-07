"""Probe domain modules are pure; `torch_probes` is the tensor-math module."""

from __future__ import annotations

from pathlib import Path

import pytest

from tests.unit.mas.test_mas_layering import impure_imports
from tests.unit.test_layering import SRC

TENSOR_MATH = {"torch_probes.py"}
PROBES = sorted(
    p for p in (SRC / "probes").glob("*.py") if p.name not in TENSOR_MATH
)


def test_probe_modules_found() -> None:
    assert {"labels.py", "gating.py"} <= {p.name for p in PROBES}


@pytest.mark.parametrize("path", PROBES, ids=lambda p: p.name)
def test_probe_domain_module_is_pure(path: Path) -> None:
    assert not impure_imports(path)
