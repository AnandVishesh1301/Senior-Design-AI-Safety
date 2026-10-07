"""Write a MAS cell's campaign tables and episode viewer pages.

Tables are zstd Parquet with a CSV twin (nested values as canonical JSON
text, so every file has flat, stable columns); viewer pages are the
self-contained HTML strings rendered by the domain viewer. Every file is
written via temp file + fsync + `os.replace`.
"""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.csv as pacsv

from senior_design_ai_safety.mas.eventlog_io import write_parquet_atomic
from senior_design_ai_safety.mas.seeding import canonical_json


def atomic_write_bytes(path: Path, data: bytes) -> Path:
    """Write bytes via temp file + fsync + `os.replace`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    try:
        with tmp.open("wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return path


def flat_row(row: Mapping[str, Any]) -> dict[str, Any]:
    """Row with nested values (mappings, lists) as canonical JSON text."""
    return {
        k: canonical_json(v) if isinstance(v, Mapping | list | tuple) else v
        for k, v in row.items()
    }


def rows_table(rows: Sequence[Mapping[str, Any]]) -> pa.Table:
    """Flat table of rows; columns in first-seen order, missing as null.

    Raises:
        ValueError: If there are no rows.
        pyarrow.ArrowInvalid: If a column mixes incompatible types.
    """
    if not rows:
        raise ValueError("no rows to write")
    flat = [flat_row(r) for r in rows]
    names = list(dict.fromkeys(k for r in flat for k in r))
    return pa.Table.from_pylist([{k: r.get(k) for k in names} for r in flat])


def write_table(
    rows: Sequence[Mapping[str, Any]], path: Path, *, csv: bool = True
) -> list[Path]:
    """Write rows as `<path>.parquet` (+ `<path>.csv`).

    Args:
        rows: JSON-valued rows.
        path: Parquet path (suffix `.parquet`).
        csv: Also write the CSV twin.

    Returns:
        The written files.
    """
    if path.suffix != ".parquet":
        raise ValueError(f"{path} must end in .parquet")
    table = rows_table(rows)
    out = [write_parquet_atomic(table, path)]
    if csv:
        sink = pa.BufferOutputStream()
        pacsv.write_csv(table, sink)
        out.append(
            atomic_write_bytes(
                path.with_suffix(".csv"), sink.getvalue().to_pybytes()
            )
        )
    return out


def write_columns(columns: Mapping[str, Sequence[Any]], path: Path) -> Path:
    """Write a columnar table (e.g. the turn table) as zstd Parquet.

    Raises:
        ValueError: If columns are empty or differ in length.
    """
    lengths = {len(v) for v in columns.values()}
    if not columns or len(lengths) != 1:
        raise ValueError(f"columns must be non-empty and equal: {lengths}")
    table = pa.table({k: pa.array(list(v)) for k, v in columns.items()})
    return write_parquet_atomic(table, path)


def write_viewers(pages: Mapping[str, str], out_dir: Path) -> list[Path]:
    """Write `<episode_id>.html` per viewer page."""
    return [
        atomic_write_bytes(out_dir / f"{episode_id}.html", html.encode())
        for episode_id, html in sorted(pages.items())
    ]
