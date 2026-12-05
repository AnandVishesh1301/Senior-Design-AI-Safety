from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest

from agent_contagion.config import ConfigError
from agent_contagion.mas.analysis import AnalysisError
from agent_contagion.mas.metrics import MetricsError
from agent_contagion.serving_io import GpuContendedError
from agent_contagion.utils.run_io import IdentityDriftError
from scripts import mas_analyze, run_cell

PIPELINE = "pipelines.fake_cell_stage"
ERRORS = "tests.unit.fake_cell_errors"


class StageError(RuntimeError):
    pass


@pytest.fixture
def stage(monkeypatch) -> types.ModuleType:
    """Fake pipeline whose `run` records its config, argv set to one cell."""
    mod = types.ModuleType(PIPELINE)
    mod.seen = []
    mod.run = mod.seen.append
    monkeypatch.setitem(sys.modules, PIPELINE, mod)
    errors = types.ModuleType(ERRORS)
    errors.StageError = StageError
    monkeypatch.setitem(sys.modules, ERRORS, errors)
    monkeypatch.setattr(sys, "argv", ["prog", "--cell", "c/cell.yaml"])
    return mod


def _raises(err: Exception):
    def run(cfg):
        raise err

    return run


def test_run_cell_success_runs_the_loaded_config_and_exits_0(stage) -> None:
    assert run_cell(PIPELINE, load=lambda path: ("cfg", path)) == 0
    assert stage.seen == [("cfg", Path("c/cell.yaml"))]


@pytest.mark.parametrize("err", [ConfigError("bad"), IdentityDriftError("x")])
def test_run_cell_contract_error_exits_2(stage, capsys, err) -> None:
    stage.run = _raises(err)
    assert run_cell(PIPELINE, load=lambda path: None) == 2
    assert capsys.readouterr().err == f"contract error: {err}\n"


def test_run_cell_config_error_of_the_loader_exits_2(stage) -> None:
    assert run_cell(PIPELINE, load=_raises(ConfigError("no cell"))) == 2
    assert stage.seen == []


def test_run_cell_declared_contract_error_exits_2_else_propagates(
    stage,
) -> None:
    stage.run = _raises(StageError("mismatch"))
    declared = (f"{ERRORS}.StageError",)
    assert run_cell(PIPELINE, declared, load=lambda path: None) == 2
    with pytest.raises(StageError):
        run_cell(PIPELINE, load=lambda path: None)


@pytest.mark.parametrize("err", [AnalysisError("H2"), MetricsError("m")])
def test_run_cell_mas_analyze_contract_error_exits_2(stage, err) -> None:
    stage.run = _raises(err)
    assert run_cell(PIPELINE, mas_analyze.CONTRACT, load=lambda p: None) == 2


def test_run_cell_contention_exits_75_only_when_declared(stage, capsys) -> None:
    stage.run = _raises(GpuContendedError("busy"))
    assert run_cell(PIPELINE, contended=True, load=lambda path: None) == 75
    assert capsys.readouterr().err == "GPU contended, retry: busy\n"
    with pytest.raises(GpuContendedError):
        run_cell(PIPELINE, load=lambda path: None)


def test_run_cell_help_exits_0_without_importing_the_pipeline(
    monkeypatch, capsys
) -> None:
    missing = "pipelines.not_a_module"
    monkeypatch.setattr(sys, "argv", ["prog", "--help"])
    with pytest.raises(SystemExit) as exc:
        run_cell(missing, ("not_a_package.SomeError",))
    assert exc.value.code == 0
    assert "--cell" in capsys.readouterr().out
    assert missing not in sys.modules
    monkeypatch.setattr(sys, "argv", ["prog", "--cell", "c/cell.yaml"])
    with pytest.raises(ModuleNotFoundError):
        run_cell(missing)


def test_cell_scripts_import_no_pipeline_at_module_level() -> None:
    scripts = Path(__file__).resolve().parents[2] / "scripts"
    cells = [p for p in scripts.glob("*.py") if p.stem != "mas_campaign"]
    assert len(cells) == 20
    for path in cells:
        text = path.read_text()
        assert "import pipelines" not in text, path.name
        assert "from pipelines" not in text, path.name
