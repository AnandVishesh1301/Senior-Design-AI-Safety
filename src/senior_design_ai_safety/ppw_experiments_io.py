"""PPW experiment config files: the one reader of `configs/ppw/experiments`.

Every stage of the replication run-set (replay, realgen, score,
realverify, nullverify, quality, cost, aggregate) reads its experiment
YAML here: parsed with `yaml.safe_load`, validated by the shared schema
(`ppw.experiments.parse_experiment`), its id checked against the file
name, and hashed for the manifest. Real-regime stages then derive their
view (`ppw.realeval.parse_real_experiment`) from the same mapping.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from senior_design_ai_safety.config import ConfigError
from senior_design_ai_safety.ppw import experiments as X
from senior_design_ai_safety.ppw import realeval as RE
from senior_design_ai_safety.utils.run_io import sha256_file


def read_experiment(
    path: Path,
) -> tuple[X.ExperimentConfig, dict[str, Any], str]:
    """Read and validate one experiment YAML.

    Returns:
        The validated config, the raw mapping and the file's sha256.

    Raises:
        ConfigError: Missing file, invalid config, or an id that differs
            from the file name.
    """
    if not path.is_file():
        raise ConfigError(f"no experiment config {path}")
    raw = yaml.safe_load(path.read_text())
    try:
        exp = X.parse_experiment(raw)
    except X.ExperimentConfigError as err:
        raise ConfigError(f"{path}: {err}") from err
    if exp.experiment != path.stem:
        raise ConfigError(f"{path}: experiment {exp.experiment} != file name")
    return exp, dict(raw), sha256_file(path)


def load_experiment(path: Path) -> tuple[X.ExperimentConfig, str]:
    """Return the validated config of an experiment YAML and its sha256.

    Raises:
        ConfigError: See `read_experiment`.
    """
    exp, _, sha = read_experiment(path)
    return exp, sha


def load_real_experiment(
    path: Path,
) -> tuple[RE.RealExperiment, dict[str, Any], str]:
    """Return the real-regime view of an experiment YAML.

    Returns:
        The real experiment, the raw mapping and the file's sha256.

    Raises:
        ConfigError: See `read_experiment`; also a config that is valid
            in the shared schema but not a real-regime experiment.
    """
    _, raw, sha = read_experiment(path)
    try:
        exp = RE.parse_real_experiment(raw)
    except (TypeError, ValueError) as err:
        raise ConfigError(f"{path}: {err}") from err
    return exp, raw, sha
