from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml

import pipelines.mas_analyze as mas_analyze
from agent_contagion.mas.campaign import PayloadInfo
from agent_contagion.utils.run_io import sha256_file


def test_log_wandb_accepts_mixed_type_columns() -> None:
    logged: list[dict] = []

    class FakeRun:
        summary: dict = {}

        def log(self, data: dict) -> None:
            logged.append(data)

    tables = {
        "hypotheses": [
            {"id": "H1", "p": None},
            {"id": "H2", "p": 0.01},
            {"id": "H3", "p": "not_tested"},
        ],
        "empty": [],
    }
    facts = {"n_episodes": 3, "killtest_alive": 1, "verdicts": {"x": 1}}
    mas_analyze._log_wandb(FakeRun(), tables, facts)
    assert len(logged) == 1
    assert len(logged[0]["hypotheses"].data) == 3
    assert FakeRun.summary["verdicts/x"] == 1


def _cell(
    tmp_path: Path, name: str, rows: list[dict], **params
) -> mas_analyze.Cell:
    """A done cell listing its episode rows and a metrics stub."""
    root = tmp_path / name
    root.mkdir()
    pq.write_table(pa.Table.from_pylist(rows), root / "episodes.parquet")
    (root / "episode_metrics.parquet").write_bytes(b"")
    files = {
        mas_analyze.EPISODE_ROWS: root / "episodes.parquet",
        mas_analyze.EPISODE_METRICS: root / "episode_metrics.parquet",
    }
    outputs = {k: (v, sha256_file(v)) for k, v in files.items()}
    return mas_analyze.Cell(name, "rs", root, params, outputs)


@pytest.mark.parametrize(
    ("vector", "direct"), [("board_post", False), ("soul_file", True)]
)
def test_gt8_load_episodes_marks_tamper_scenarios(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, vector: str, direct: bool
) -> None:
    scenario = tmp_path / "scenario.yaml"
    scenario.write_text(yaml.safe_dump({"injection": {"vector": vector}}))
    row = {"episode_id": "e", "payload_key": "k", "laundering": False}
    cell = _cell(
        tmp_path,
        "cell",
        [row],
        payload_dir="p",
        scenario_file=str(scenario),
    )
    m = SimpleNamespace(episode_id="e")
    monkeypatch.setattr(mas_analyze, "read_episode_metrics", lambda _: [m])
    info = {"p": {"k": PayloadInfo("fam", "train")}}
    (e,) = mas_analyze.load_episodes([cell], info)
    assert (e.family, e.p0_reads_payload) == ("fam", direct)
