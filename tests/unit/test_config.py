from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from senior_design_ai_safety.config import ConfigError, load_config


def _cell(tmp: Path, params: dict) -> Path:
    p = tmp / "cell.yaml"
    p.write_text(
        yaml.safe_dump(
            {
                "run_set_id": "20261004_x",
                "project": "p",
                "stage": "gen",
                "cell_id": "seed-0",
                "params": params,
            }
        )
    )
    return p


def test_load_config_without_labkit_env_defaults_paths(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.delenv("LAB_CELL_DIR_NFS", raising=False)
    monkeypatch.delenv("LAB_CELL_DIR_LOCAL", raising=False)
    cfg = load_config(_cell(tmp_path, {"seed": 3}))
    assert cfg.params == {"seed": 3}
    assert cfg.paths.cell_nfs == tmp_path and cfg.paths.cell_local is None


def test_unpinned_model_revision_raises(tmp_path: Path) -> None:
    with pytest.raises(ConfigError):
        load_config(_cell(tmp_path, {"model": "x/y", "revision": ""}))


def test_model_mapping_carries_its_own_revision(tmp_path: Path) -> None:
    model = {"model_id": "x/y", "revision": "a" * 40, "dtype": "bfloat16"}
    cfg = load_config(_cell(tmp_path, {"model": model}))
    assert cfg.params["model"] == model
    with pytest.raises(ConfigError, match="revision"):
        load_config(_cell(tmp_path, {"model": {**model, "revision": ""}}))
    with pytest.raises(ConfigError, match="revision"):
        load_config(_cell(tmp_path, {"model": {"model_id": "x/y"}}))
