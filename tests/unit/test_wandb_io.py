from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest

from agent_contagion.config import CellConfig, ConfigError, Paths
from agent_contagion.utils import wandb_io


def _cfg(params: dict, local: Path | None = None) -> CellConfig:
    return CellConfig(
        run_set_id="20261006_x",
        project="p",
        stage="gen",
        cell_id="seed-0",
        code_sha="abc",
        params=params,
        paths=Paths(Path("/nfs/cell"), local),
    )


def test_run_settings_without_wandb_block_is_none() -> None:
    assert wandb_io.run_settings(_cfg({"seed": 0}), "mas-sandbox") is None


def test_run_settings_unknown_track_raises() -> None:
    with pytest.raises(ConfigError):
        wandb_io.run_settings(_cfg({"wandb": {"log": True}}), "nope")


def test_run_settings_groups_by_run_set_and_tags_smoke(monkeypatch) -> None:
    monkeypatch.setenv("LAB_SMOKE", "1")
    s = wandb_io.run_settings(
        _cfg({"wandb": {"tags": ["headline"]}, "seed": 3}, Path("/l")),
        "ppw-replication",
    )
    assert s["group"] == "20261006_x" and s["job_type"] == "gen"
    assert s["name"] == "gen/seed-0" and s["dir"] == "/l"
    assert s["tags"] == ["headline", "ppw-replication", "smoke"]
    assert s["config"]["params"] == {"seed": 3}
    assert s["project"] == wandb_io.PROJECT


def test_run_settings_entity_is_the_cells_or_unset() -> None:
    unset = _cfg({"wandb": {"mode": "offline"}})
    assert wandb_io.run_settings(unset, "mas-sandbox")["entity"] is None
    given = _cfg({"wandb": {"entity": "team"}})
    assert wandb_io.run_settings(given, "mas-sandbox")["entity"] == "team"


def test_run_settings_id_is_deterministic_per_cell(monkeypatch) -> None:
    monkeypatch.delenv("LAB_SMOKE", raising=False)
    a = wandb_io.run_settings(_cfg({"wandb": {"x": 1}}), "mas-sandbox")
    b = wandb_io.run_settings(_cfg({"wandb": {"x": 1}}), "mas-sandbox")
    assert a["id"] == b["id"] and len(a["id"]) == 24
    assert "smoke" not in a["tags"]


def test_wandb_run_marks_failed_run_and_reraises(
    monkeypatch, tmp_path: Path
) -> None:
    finished = []
    run = types.SimpleNamespace(
        finish=lambda exit_code=0: finished.append(exit_code)
    )
    fake = types.SimpleNamespace(init=lambda **kw: run)
    monkeypatch.setitem(sys.modules, "wandb", fake)
    cfg = _cfg({"wandb": {"mode": "offline"}}, tmp_path)
    with pytest.raises(RuntimeError):
        with wandb_io.wandb_run(cfg, "mas-sandbox"):
            raise RuntimeError("boom")
    assert finished == [1]


def test_wandb_run_no_block_yields_none() -> None:
    with wandb_io.wandb_run(_cfg({}), "mas-sandbox") as run:
        assert run is None
