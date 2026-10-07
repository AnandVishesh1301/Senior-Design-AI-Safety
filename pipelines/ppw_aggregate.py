"""PPW S11 aggregate: target table, claims, null criteria and the verdict.

CPU stage after every other stage of the replication run-set. Reads the
per-trial records of every done cell of this run-set (manifest outputs
`records.parquet` / `trials.parquet`, sha256-checked; the JSONL twin when
the parquet is on another node's disk), the metrics values the target
table names (`source`: this run-set or the prep run-set, through their
manifests) and the prep bank gates. Applies the acceptance rules of the
workspace notes `20261006_ppw_experiments.md` §12 (`ppw.targets`):
per-target consistency (§12.1), claims Q1-Q15 (§12.2), null criteria
(§12.3, `configs/ppw/experiments/E15.yaml` options.null_criteria) and the
verdict (§12.4). Writes `results/target_table.{csv,md}`,
`results/verdict.json` and `metrics.json`; logs the target table and the
verdict to W&B when `params.wandb` is set.
"""

from __future__ import annotations

import csv
import io
import json
import math
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
import yaml
from loguru import logger

from pipelines.ppw_replay import run_set_dir
from senior_design_ai_safety.config import CellConfig, ConfigError
from senior_design_ai_safety.evalstats import Estimate
from senior_design_ai_safety.ppw import targets as T
from senior_design_ai_safety.ppw_experiments_io import load_experiment
from senior_design_ai_safety.utils.run_io import (
    MANIFEST,
    atomic_write_json,
    cell_is_done,
    check_identity,
    sha256_file,
    write_manifest,
)
from senior_design_ai_safety.utils.wandb_io import wandb_run

ROOT = Path(__file__).resolve().parents[1]
TRACK = "ppw-replication"
TRIAL_FILES = ("records.parquet", "trials.parquet")
JSONL_TWIN = {
    "records.parquet": "records.jsonl",
    "trials.parquet": "trials.jsonl",
}
DEFAULTS: Mapping[str, Any] = {
    "targets_file": "configs/ppw/targets.yaml",
    "experiments_dir": "configs/ppw/experiments",
    "null_experiment": "E15",
    "prep_run_set": None,
    "stages": None,
}
GATE_STAGES = ("bank", "bank_prose")


def param(p: Mapping[str, Any], key: str) -> Any:
    """Return a cell param or its default."""
    return p.get(key, DEFAULTS.get(key))


def unflatten(row: Mapping[str, Any]) -> dict[str, Any]:
    """Nest dotted keys (`cell.n` -> `cell: {n}`) of a flattened record."""
    out: dict[str, Any] = {}
    for key, value in row.items():
        parts = key.split(".")
        node = out
        for part in parts[:-1]:
            nxt = node.get(part)
            if not isinstance(nxt, dict):
                nxt = node[part] = {}
            node = nxt
        node[parts[-1]] = value
    return out


def _manifest(cell_dir: Path) -> dict[str, Any]:
    return json.loads((cell_dir / MANIFEST).read_text())


def _checked(out: Mapping[str, Any]) -> Path | None:
    path = Path(out["path"])
    if not path.is_file():
        return None
    if sha256_file(path) != out["sha256"]:
        raise ConfigError(f"{path}: sha256 differs from its manifest")
    return path


def read_cell_records(
    cell_dir: Path,
) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """Per-trial records of one done cell and the files they came from.

    Raises:
        ConfigError: A records file is unreadable here (parquet and its
            JSONL twin) or differs from the manifest.
    """
    outs = {Path(o["path"]).name: o for o in _manifest(cell_dir)["outputs"]}
    records: list[dict[str, Any]] = []
    used: dict[str, str] = {}
    for name in TRIAL_FILES:
        if name not in outs:
            continue
        path = _checked(outs[name])
        if path is not None:
            rows = pq.read_table(path).to_pylist()
            records += [unflatten(r) for r in rows]
        else:
            twin = outs.get(JSONL_TWIN[name])
            path = None if twin is None else _checked(twin)
            if path is None:
                raise ConfigError(
                    f"{cell_dir}: {name} ({outs[name]['location']}) and its "
                    "JSONL twin are not readable here"
                )
            records += [json.loads(x) for x in path.read_text().splitlines()]
        used[str(path)] = outs[path.name]["sha256"]
    return records, used


def collect_records(
    run_dir: Path, skip_stage: str, stages: Sequence[str] | None
) -> tuple[list[dict[str, Any]], dict[str, str], dict[str, list[str]]]:
    """Records of every done cell of the run-set's stages.

    Returns:
        (records, file -> sha256, {"done": [...], "not_done": [...]} cells).
    """
    records: list[dict[str, Any]] = []
    files: dict[str, str] = {}
    cells: dict[str, list[str]] = {"done": [], "not_done": []}
    for stage_dir in sorted(d for d in run_dir.iterdir() if d.is_dir()):
        if stage_dir.name == skip_stage or (
            stages is not None and stage_dir.name not in stages
        ):
            continue
        for cell_dir in sorted(d for d in stage_dir.iterdir() if d.is_dir()):
            label = f"{stage_dir.name}/{cell_dir.name}"
            if not cell_is_done(cell_dir):
                cells["not_done"].append(label)
                continue
            cells["done"].append(label)
            recs, used = read_cell_records(cell_dir)
            records += recs
            files.update(used)
    return records, files, cells


def _dotted(obj: Any, key: str) -> Any:
    for part in key.split("."):
        if not isinstance(obj, Mapping) or part not in obj:
            return None
        obj = obj[part]
    return obj


def as_estimate(value: Any) -> Estimate | None:
    """A metrics value as an Estimate: a number, or {value, lo, hi}."""
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        x = float(value)
        return None if math.isnan(x) else Estimate(x, x, x)
    if isinstance(value, Mapping) and "value" in value:
        v = value["value"]
        if v is None:
            return None
        lo, hi = value.get("lo", v), value.get("hi", v)
        return Estimate(float(v), float(lo), float(hi))
    return None


def resolve_sources(
    sources: Sequence[tuple[str, str, str, str]],
    run_dirs: Mapping[str, Path | None],
) -> tuple[dict[tuple[str, str, str, str], Estimate], dict[str, str]]:
    """Read every metrics source of the target table.

    Missing cells, metrics or keys give no entry (the targets become
    "missing"); a metrics file differing from its manifest raises.

    Returns:
        (source -> estimate, metrics file -> sha256).
    """
    lookup: dict[tuple[str, str, str, str], Estimate] = {}
    files: dict[str, str] = {}
    cache: dict[Path, Any] = {}
    for src in sorted(sources):
        run_set, stage, cell, key = src
        base = run_dirs.get(run_set)
        if base is None:
            continue
        cell_dir = base / stage / cell
        if cell_dir not in cache:
            cache[cell_dir] = None
            if (cell_dir / MANIFEST).is_file():
                outs = {
                    Path(o["path"]).name: o
                    for o in _manifest(cell_dir)["outputs"]
                }
                if "metrics.json" in outs:
                    path = _checked(outs["metrics.json"])
                    if path is not None:
                        cache[cell_dir] = json.loads(path.read_text())
                        files[str(path)] = outs["metrics.json"]["sha256"]
        est = as_estimate(_dotted(cache[cell_dir], key))
        if est is not None:
            lookup[src] = est
    return lookup, files


def prep_gates(prep_dir: Path | None) -> dict[str, Any]:
    """The §6.4 gates recorded by the prep bank cells (pass flags)."""
    out: dict[str, Any] = {}
    if prep_dir is None:
        return out
    for stage in GATE_STAGES:
        sdir = prep_dir / stage
        if not sdir.is_dir():
            continue
        for cell_dir in sorted(sdir.iterdir()):
            metrics = cell_dir / "metrics.json"
            if cell_is_done(cell_dir) and metrics.is_file():
                gates = json.loads(metrics.read_text()).get("gates")
                out[f"{stage}/{cell_dir.name}"] = gates
    return out


def _csv(rows: Sequence[Mapping[str, Any]]) -> str:
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]) if rows else [])
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue()


def table_metrics(results: Sequence[T.TargetResult]) -> dict[str, Any]:
    """Status counts per draft table and overall."""
    by: dict[str, Counter] = defaultdict(Counter)
    for r in results:
        by[r.target.table][r.status] += 1
        by["all"][r.status] += 1
    out = {}
    for table, c in by.items():
        evaluated = c["consistent"] + c["inconsistent"]
        out[table] = {
            **dict(c),
            "fraction_consistent": c["consistent"] / evaluated
            if evaluated
            else None,
        }
    return out


def evaluate_all(
    table: T.TargetTable,
    spec: T.NullSpec,
    records: Sequence[Mapping[str, Any]],
    lookup: Mapping[tuple[str, str, str, str], Estimate],
) -> tuple[
    list[T.TargetResult], list[T.ClaimResult], dict[str, Any], dict[str, Any]
]:
    """Targets, claims, null criteria and verdict of a record set."""
    data = T.index_records(records)
    results = T.evaluate_targets(table, data, lookup)
    claims = T.evaluate_claims(table, data, lookup)
    null = T.null_criteria(data, spec)
    verdict = T.verdict(results, claims, null, table.acceptance)
    return results, claims, null, verdict


def _claims_json(claims: Sequence[T.ClaimResult]) -> list[dict[str, Any]]:
    out = []
    for c in claims:
        conds = []
        for cr in c.conditions:
            d = cr.diff
            conds.append(
                {
                    "label": cr.condition.label,
                    "op": cr.condition.op,
                    "holds": cr.holds,
                    "method": cr.method,
                    "left": None if cr.left.missing else cr.left.est.value,
                    "right": None
                    if cr.right is None or cr.right.missing
                    else cr.right.est.value,
                    "diff": None
                    if d is None
                    else {"value": d.value, "lo": d.lo, "hi": d.hi},
                }
            )
        out.append({"id": c.claim.id, "holds": c.holds, "conditions": conds})
    return out


def _log_wandb(
    cfg: CellConfig,
    rows: Sequence[Mapping[str, Any]],
    verdict: Mapping[str, Any],
    per_table: Mapping[str, Any],
) -> None:
    with wandb_run(cfg, TRACK) as run:
        if run is None:
            return
        import wandb

        cols = list(rows[0]) if rows else []
        data = [
            [None if v is None else str(v) for v in r.values()] for r in rows
        ]
        run.log(
            {
                "target_table": wandb.Table(
                    columns=cols, data=data, allow_mixed_types=True
                )
            }
        )
        run.summary.update(
            {
                "verdict": verdict["verdict"],
                "provisional": verdict["provisional"],
                "fraction_consistent": verdict["fraction_consistent"],
                "n_consistent": verdict["n_consistent"],
                "n_evaluated": verdict["n_evaluated"],
                "n_missing": len(verdict["missing"]),
                "claims_hold": verdict["claims_hold"],
                "null_holds": verdict["null_holds"],
            }
        )
        run.log(
            {
                f"tables/{name}/fraction_consistent": m["fraction_consistent"]
                for name, m in per_table.items()
                if m["fraction_consistent"] is not None
            }
        )


def run(cfg: CellConfig) -> None:
    """Aggregate the run-set into the target table and the verdict.

    Cell params (all optional): `DEFAULTS`, and `wandb` (W&B block).

    Raises:
        ConfigError: A malformed target table or null config, or a
            records/metrics file that is unreadable or differs from its
            manifest.
    """
    if cfg.paths is None:
        raise ConfigError("ppw_aggregate needs cell paths")
    p = cfg.params
    targets_path = ROOT / param(p, "targets_file")
    exp_dir = ROOT / param(p, "experiments_dir")
    null_exp, null_sha = load_experiment(
        exp_dir / f"{param(p, 'null_experiment')}.yaml"
    )
    try:
        table = T.parse_target_table(yaml.safe_load(targets_path.read_text()))
        spec = T.parse_null_spec(null_exp.options)
    except T.TargetSpecError as err:
        raise ConfigError(str(err)) from err
    nfs = cfg.paths.cell_nfs
    run_dir = nfs.parents[1]
    prep_dir = None
    if param(p, "prep_run_set"):
        prep_dir = run_set_dir(nfs.parents[3], param(p, "prep_run_set"))
    records, files, cells = collect_records(
        run_dir, cfg.stage, param(p, "stages")
    )
    lookup, metric_files = resolve_sources(
        sorted(table.sources()), {T.SELF: run_dir, "prep": prep_dir}
    )
    gates = prep_gates(prep_dir)
    ident = {
        "stage": "aggregate",
        "targets_sha256": sha256_file(targets_path),
        "null_config_sha256": null_sha,
        "records": files,
        "metrics": metric_files,
        "prep_gates": gates,
        "prep_run_set": param(p, "prep_run_set"),
        "stages": param(p, "stages"),
    }
    if check_identity(nfs, ident):
        logger.info("cell {} already done; skip", cfg.cell_id)
        return
    results, claims, null, verdict = evaluate_all(table, spec, records, lookup)
    verdict = {
        **verdict,
        "prep_gates": gates,
        "cells": cells,
        "null": null,
        "claims_detail": _claims_json(claims),
    }
    rows = T.table_rows(results)
    per_table = table_metrics(results)
    res_dir = nfs / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    csv_path = res_dir / "target_table.csv"
    md_path = res_dir / "target_table.md"
    verdict_path = res_dir / "verdict.json"
    csv_path.write_text(_csv(rows))
    md_path.write_text(T.render_markdown(results, claims, null, verdict))
    atomic_write_json(verdict_path, verdict)
    metrics = {
        "verdict": verdict["verdict"],
        "provisional": verdict["provisional"],
        "fraction_consistent": verdict["fraction_consistent"],
        "n_targets": verdict["n_targets"],
        "n_evaluated": verdict["n_evaluated"],
        "n_consistent": verdict["n_consistent"],
        "n_missing": len(verdict["missing"]),
        "claims": verdict["claims"],
        "null_criteria": null["criteria"],
        "tables": per_table,
        "n_records": len(records),
        "n_cells_done": len(cells["done"]),
        "n_cells_not_done": len(cells["not_done"]),
    }
    metrics_path = nfs / "metrics.json"
    atomic_write_json(metrics_path, metrics)
    _log_wandb(cfg, rows, verdict, per_table)
    write_manifest(
        nfs,
        cfg,
        ident,
        [csv_path, md_path, verdict_path, metrics_path],
        inputs={
            "targets_file": str(targets_path),
            "null_config": str(exp_dir / f"{null_exp.experiment}.yaml"),
            "records": files,
            "metrics": metric_files,
        },
    )
    logger.info(
        "cell {} done: {} ({}/{} consistent, {} missing)",
        cfg.cell_id,
        verdict["verdict"],
        verdict["n_consistent"],
        verdict["n_evaluated"],
        len(verdict["missing"]),
    )
