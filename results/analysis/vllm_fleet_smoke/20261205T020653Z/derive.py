"""Summarise the vLLM fleet smoke per GPU type and driver.

Reads the `metrics.json` of every finished cell of smoke run-set
`20261006_vllm-fleet_smoke2` (`scripts.smoke_vllm`, one cell per machine)
and writes `numbers.json`: one row per cell with the sha256 of its source
file. Machine names are left out.

Usage: derive.py <smoke_run_set_dir> <out_dir>
"""

from __future__ import annotations

import hashlib
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

FIELDS = (
    "device",
    "driver",
    "torch",
    "torch_cuda",
    "vllm",
    "gpu_mem_gb",
    "server_gpu_mib",
    "compat_markers",
    "torch_matmul_rel_err",
)


def main(run_set_dir: Path, out_dir: Path) -> None:
    """Write `numbers.json` for the finished cells under `run_set_dir`."""
    card = json.loads((run_set_dir / "run_set.json").read_text())
    cell_dirs = sorted(p.parent for p in run_set_dir.glob("*/*/cell.yaml"))
    cells = []
    for cell_dir in cell_dirs:
        metrics_path = cell_dir / "metrics.json"
        if not metrics_path.is_file():
            continue
        if not (cell_dir / "manifest.json").is_file():
            raise FileNotFoundError(f"{cell_dir}: metrics without a manifest")
        metrics = json.loads(metrics_path.read_text())
        row = {k: metrics[k] for k in FIELDS}
        row["source_sha256"] = hashlib.sha256(
            metrics_path.read_bytes()
        ).hexdigest()
        cells.append(row)
    cells.sort(key=lambda r: (r["driver"], r["device"]))
    out = {
        "run_set_id": card["run_set_id"],
        "smoke": card["smoke"],
        "code_sha": card["code_sha"],
        "uv_lock_sha256": card["uv_lock_sha256"],
        "script_sha256": hashlib.sha256(
            Path(__file__).read_bytes()
        ).hexdigest(),
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "n_cells": len(cell_dirs),
        "n_cells_done": len(cells),
        "done_means": "two greedy completions matched, the server stayed "
        "within gpu_mem_gb and the bf16 matmul relative error was at most "
        "2e-2 (pipelines/smoke_vllm.py)",
        "cells": cells,
    }
    out_dir.mkdir(parents=True, exist_ok=False)
    (out_dir / "numbers.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
