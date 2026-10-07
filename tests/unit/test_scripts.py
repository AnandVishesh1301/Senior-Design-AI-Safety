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
        "scripts.ppw_scale_gen",
        "scripts.ppw_scale_score",
        "scripts.ppw_scale_verify",
        "scripts.ppw_scale_aggregate",
        "scripts.ppw_throughput",
        "scripts.mas_episodes",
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


PPW_REPL_SCRIPTS = (
    "scripts.ppw_replay",
    "scripts.ppw_realgen",
    "scripts.ppw_score",
    "scripts.ppw_realverify",
    "scripts.ppw_nullverify",
    "scripts.ppw_quality",
    "scripts.ppw_cost",
    "scripts.ppw_aggregate",
)
_HELP_LOOP = """
import importlib, sys
for mod in sys.argv[1:]:
    sys.argv = [mod, "--help"]
    try:
        importlib.import_module(mod).main()
    except SystemExit as err:
        assert err.code == 0, (mod, err.code)
    else:
        raise AssertionError(mod)
"""


def test_ppw_replication_scripts_help() -> None:
    env = {"PYTHONPATH": f"{ROOT / 'src'}:{ROOT}", "PATH": "/usr/bin:/bin"}
    r = subprocess.run(
        [sys.executable, "-c", _HELP_LOOP, *PPW_REPL_SCRIPTS],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert r.returncode == 0, r.stderr
    for mod in PPW_REPL_SCRIPTS:
        assert f"usage: {mod}" in r.stdout
