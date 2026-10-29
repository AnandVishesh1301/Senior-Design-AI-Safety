from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from senior_design_ai_safety import ppw_experiments_io as xio
from senior_design_ai_safety.config import ConfigError
from senior_design_ai_safety.utils.run_io import sha256_file

EXP_DIR = (
    Path(__file__).resolve().parents[2] / "configs" / "ppw" / "experiments"
)
REAL = {
    "experiment": "E03",
    "table": "t",
    "regime": "real",
    "codeword": "4x12",
    "verifiers": ["lr"],
    "lengths": [50],
    "prefixes": ["generic"],
    "trials_per_cell": 3,
    "models": ["qwen25_05b"],
    "seed": 3,
    "generation": {"arms": {"ppw": {"sampler": "ppw"}}},
}


def _write(tmp_path: Path, raw: dict, name: str | None = None) -> Path:
    path = tmp_path / f"{name or raw['experiment']}.yaml"
    path.write_text(yaml.safe_dump(raw))
    return path


def test_read_experiment_returns_config_raw_and_sha(tmp_path) -> None:
    path = _write(tmp_path, REAL)
    exp, raw, sha = xio.read_experiment(path)
    assert exp.experiment == "E03" and exp.regime == "real"
    assert raw == REAL and sha == sha256_file(path)
    assert xio.load_experiment(path) == (exp, sha)
    real, raw2, sha2 = xio.load_real_experiment(path)
    assert (real.codeword, real.seed, real.lengths) == ("4x12", 3, (50,))
    assert raw2["generation"] == REAL["generation"] and sha2 == sha


@pytest.mark.parametrize(
    ("raw", "name", "match"),
    [
        (REAL, "E04", "!= file name"),
        ({**REAL, "verifiers": ["fancy"]}, None, "verifiers"),
        ({**REAL, "typo": 1}, None, "unknown keys"),
        (
            {**REAL, "regime": "replay", "prefixes": [], "models": []},
            None,
            "real",
        ),
    ],
)
def test_bad_experiment_files_are_contract_errors(
    tmp_path, raw, name, match
) -> None:
    path = _write(tmp_path, raw, name)
    with pytest.raises(ConfigError, match=match):
        xio.load_real_experiment(path)


def test_missing_experiment_file_is_contract_error(tmp_path) -> None:
    with pytest.raises(ConfigError, match="no experiment config"):
        xio.read_experiment(tmp_path / "E01.yaml")


@pytest.mark.parametrize(
    "path", sorted(EXP_DIR.glob("E*.yaml")), ids=lambda p: p.stem
)
def test_shipped_configs_load(path: Path) -> None:
    exp, raw, _ = xio.read_experiment(path)
    if exp.regime == "real" and ("generation" in raw or exp.generations):
        real, _, _ = xio.load_real_experiment(path)
        assert real.generations == (exp.generations or exp.experiment)
        assert real.scopes == (exp.scopes or ("message",))
        assert real.analyses == exp.analyses
