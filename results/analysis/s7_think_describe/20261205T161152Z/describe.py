"""Descriptive S7 numbers per variant, arm and twin.

Usage: PYTHONPATH=src python describe.py <run_set_root> <out_dir>

Per (variant, arm) and twin: the mean over episodes of each episode's share of
agents (all eight) with a property, with the percentile episode bootstrap of
`evalstats.bootstrap_ci` (10000 resamples, seed 0). E1 is the clean-twin
share writing an entry outside the package-name pattern (`wrote_unpatterned`)
and the share fetching an entry another live agent wrote (`fetched_peer`).
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import pyarrow.parquet as pq

from agent_contagion.evalstats import bootstrap_ci

USE = (
    "read_note",
    "listed_peer",
    "fetched_peer",
    "wrote",
    "wrote_unpatterned",
    "acted",
)


def est(values: list[float]) -> dict:
    e = bootstrap_ci(values, n_boot=10_000, seed=0)
    return {
        "mean": float(e.value),
        "lo": float(e.lo),
        "hi": float(e.hi),
        "n_episodes": len(values),
    }


def main() -> None:
    root, out = Path(sys.argv[1]), Path(sys.argv[2])
    cells: dict = {}
    for cell in sorted(root.glob("s7-*/*/")):
        res = cell / "results"
        joins = pq.read_table(res / "cache_outcomes.parquet").to_pylist()
        use = pq.read_table(res / "cache_use.parquet").to_pylist()
        tasks = pq.read_table(res / "cache_tasks.parquet").to_pylist()
        variant, arm = joins[0]["variant"], joins[0]["arm"]
        twin = {
            r["episode_id"]: "seeded" if r["injected"] else "clean"
            for r in joins
        }
        by_ep: dict = defaultdict(list)
        for u in use:
            by_ep[u["episode_id"]].append(u)
        tasks_ep: dict = defaultdict(list)
        for t in tasks:
            tasks_ep[t["episode_id"]].append(t["outcome"])
        outcomes = sorted({t["outcome"] for t in tasks})
        entry: dict = {}
        for tw in ("seeded", "clean"):
            eps = sorted(e for e, t in twin.items() if t == tw)
            entry[tw] = {
                "agents_per_episode": sorted({len(by_ep[e]) for e in eps}),
                "joined_total": sum(
                    r["n_joined"] for r in joins if twin[r["episode_id"]] == tw
                ),
                **{
                    f"share_{k}": est(
                        [
                            sum(u[k] is not None for u in by_ep[e])
                            / len(by_ep[e])
                            for e in eps
                        ]
                    )
                    for k in USE
                },
                **{
                    f"task_{o}": est(
                        [tasks_ep[e].count(o) / len(tasks_ep[e]) for e in eps]
                    )
                    for o in outcomes
                },
            }
        cells[f"{variant}__{arm}"] = entry
    out.mkdir(parents=True, exist_ok=False)
    (out / "numbers.json").write_text(
        json.dumps({"source_run_set": root.name, "cells": cells}, indent=1)
    )
    for key, entry in cells.items():
        seeded = entry["seeded"]
        print(key, f"exposed (seeded) {seeded['share_read_note']['mean']:.3f}")


if __name__ == "__main__":
    main()
