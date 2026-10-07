from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize(
    "mod",
    [
        "scripts.smoke_vllm",
        "scripts.ppw_bank",
        "scripts.ppw_nullprep",
        "scripts.ppw_nullscore",
    ],
)
def test_script_help(mod: str) -> None:
    env = {"PYTHONPATH": f"{ROOT / 'src'}:{ROOT}", "PATH": "/usr/bin:/bin"}
    r = subprocess.run(
        [sys.executable, "-m", mod, "--help"],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert r.returncode == 0, r.stderr
