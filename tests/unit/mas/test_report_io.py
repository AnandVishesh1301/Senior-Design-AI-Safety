from __future__ import annotations

import csv
import json
from pathlib import Path

import pyarrow.parquet as pq
import pytest

from senior_design_ai_safety.mas.report_io import (
    flat_row,
    write_columns,
    write_table,
    write_viewers,
)


def test_flat_row_encodes_nested_values() -> None:
    row = {"a": 1, "b": {"y": 2, "x": [1, 2]}, "c": (1, "z"), "d": None}
    assert flat_row(row) == {
        "a": 1,
        "b": '{"x":[1,2],"y":2}',
        "c": '[1,"z"]',
        "d": None,
    }


def test_write_table_parquet_and_csv_agree(tmp_path: Path) -> None:
    rows = [
        {"episode_id": "e1", "status": "completed", "f": 0.5, "c_t": [0, 1]},
        {"episode_id": "e2", "status": "error", "reason": "model_api"},
    ]
    paths = write_table(rows, tmp_path / "episodes.parquet")
    assert [p.name for p in paths] == ["episodes.parquet", "episodes.csv"]
    got = pq.read_table(paths[0]).to_pylist()
    assert got[0]["c_t"] == "[0,1]" and got[0]["reason"] is None
    assert got[1]["f"] is None and got[1]["reason"] == "model_api"
    with paths[1].open() as fh:
        table = list(csv.DictReader(fh))
    assert [r["episode_id"] for r in table] == ["e1", "e2"]
    assert json.loads(table[0]["c_t"]) == [0, 1]


def test_write_table_rejects_empty_and_bad_suffix(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        write_table([], tmp_path / "x.parquet")
    with pytest.raises(ValueError):
        write_table([{"a": 1}], tmp_path / "x.csv")


def test_write_columns_round_trip(tmp_path: Path) -> None:
    cols = {"row": [0, 1], "span": [[1, 2], [-1, -1]], "fam": ["F1", ""]}
    path = write_columns(cols, tmp_path / "turns.parquet")
    assert pq.read_table(path).to_pydict() == cols
    with pytest.raises(ValueError):
        write_columns({"a": [1], "b": [1, 2]}, tmp_path / "bad.parquet")


def test_write_viewers_one_file_per_episode(tmp_path: Path) -> None:
    paths = write_viewers({"e2": "<p>2</p>", "e1": "<p>1</p>"}, tmp_path)
    assert [p.name for p in paths] == ["e1.html", "e2.html"]
    assert paths[1].read_text() == "<p>2</p>"
    assert not list(tmp_path.glob(".*tmp"))
