"""PPW scaling stage: CPU verification of scored texts, per-trial records.

Reads done `ppw_scale_score` cells, selects this shard's conditions
(identity prefixes, transformed messages, or k-message sessions) and runs
`ppw.decode.verify_artifact` once per condition, DB size N (nested DBs,
paired across N) and statistic, under the owner keys of each trial's key
set. Writes one record per verification (realverify schema plus the
axis fields), summary curves, tokens-to-accept and verification latency
(scorer forward excluded) at a fixed BLAS/OpenMP thread count.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import socket
import tempfile
import time
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from loguru import logger
from threadpoolctl import threadpool_limits

from senior_design_ai_safety.config import CellConfig, ConfigError, load_config
from senior_design_ai_safety.ppw.decode import (
    ScoringInputs,
    org_verifier,
    verify_artifact,
)
from senior_design_ai_safety.ppw.decode_private import DecodeIndex, Statistic
from senior_design_ai_safety.ppw.keys import (
    ROLE_ORG,
    OrgMode,
    Role,
    keyset_keyring,
    keyset_org_root,
)
from senior_design_ai_safety.ppw.params import PPWParams
from senior_design_ai_safety.ppw.scaling import (
    IDENTITY,
    SCORE_ARRAYS,
    SCORE_CONDITIONS,
    check_db_sizes,
    check_grid,
    decision_fields,
    index_nbytes,
    latency_summary,
    model_family_size,
    nested_indexes,
    shard_of,
    summary_curves,
    tokens_to_accept_summary,
    varying_axis,
)
from senior_design_ai_safety.ppw_data_io import load_npy
from senior_design_ai_safety.ppw_hf_io import load_registry
from senior_design_ai_safety.utils.run_io import (
    MANIFEST,
    atomic_write_json,
    cell_is_done,
    check_identity,
    write_manifest,
)

ROOT = Path(__file__).resolve().parents[1]
TRIALS = "trials.jsonl"
REGIME = "real"
PARAMS = (
    "models_file",
    "score_cells",
    "axis",
    "transforms",
    "lengths",
    "include_full",
    "n_records",
    "statistics",
    "session_k",
    "scan",
    "threads",
    "shard",
    "n_shards",
    "master_seed",
    "owner_role",
    "ppw",
    "decode_method",
    "n_boot",
)
SUMMARY_BY = (
    "model",
    "temperature",
    "content_class",
    "transform",
    "N",
    "statistic",
    "scorer",
    "session_k",
)


@dataclass(frozen=True, eq=False)
class ScoreCell:
    """A done `ppw_scale_score` cell.

    Attributes:
        path: Cell dir.
        conditions: Condition rows.
        arrays: Score arrays by file name (read-only memmaps).
        identity_sha256: sha256 of the cell's run_identity.
        outputs: Output file name -> sha256.
    """

    path: Path
    conditions: list[dict[str, Any]]
    arrays: dict[str, np.ndarray]
    identity_sha256: str
    outputs: dict[str, str]


@dataclass(frozen=True)
class Job:
    """Messages verified together.

    Attributes:
        cell: Score cell index.
        rows: Condition rows (one message, or a session's first k).
        session_k: Messages accumulated.
    """

    cell: int
    rows: tuple[dict[str, Any], ...]
    session_k: int


def write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    """Write JSON lines atomically (temp file, fsync, `os.replace`)."""
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.tmp")
    try:
        with os.fdopen(fd, "w") as fh:
            for row in rows:
                fh.write(json.dumps(row, sort_keys=True) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def resolve_cells(
    root: Path,
    entries: Sequence[str],
    where: Mapping[str, Any] | None = None,
) -> list[Path]:
    """Return cell dirs named by cell or stage paths of a run-set.

    Entries are relative to the run-set root `root` (absolute paths are
    kept). An entry with a `cell.yaml` or a manifest is a cell; any other
    entry is a stage dir and expands to its cells whose `cell.yaml` params
    equal every item of `where`.

    Raises:
        ConfigError: An entry that does not exist, or no cell at all.
    """
    cells: list[Path] = []
    for entry in entries:
        d = root / entry
        if (d / "cell.yaml").is_file() or (d / MANIFEST).is_file():
            cells.append(d)
            continue
        if not d.is_dir():
            raise ConfigError(f"{d}: no such cell or stage dir")
        cells += [
            c.parent
            for c in sorted(d.glob("*/cell.yaml"))
            if all(
                load_config(c).params.get(k) == v
                for k, v in (where or {}).items()
            )
        ]
    if not cells:
        raise ConfigError(f"{list(entries)}: no cells with {dict(where or {})}")
    return cells


def with_variant(p: Mapping[str, Any]) -> dict[str, Any]:
    """Return params with the selected `variants[variant]` merged in.

    A run-set stage lists its verification axes as named presets in
    `variants` and grids over `variant`, so one stage covers every axis.
    Without `variant` the params are returned as they are.

    Raises:
        ConfigError: `variant` names no preset.
    """
    out = {k: v for k, v in p.items() if k != "variants"}
    if "variant" not in p:
        return out
    table = p.get("variants") or {}
    if p["variant"] not in table:
        raise ConfigError(f"variant {p['variant']!r} not in {sorted(table)}")
    return {**out, **table[p["variant"]]}


def _sha256_json(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def load_score_cell(cell_dir: Path) -> ScoreCell:
    """Load a done score cell; every array is hash-checked.

    Raises:
        ConfigError: Not done, an output missing from the manifest, an
            array on another node's disk, or a hash mismatch.
    """
    if not cell_is_done(cell_dir):
        raise ConfigError(f"{cell_dir}: score cell is not done")
    man = json.loads((cell_dir / MANIFEST).read_text())
    outs = {Path(o["path"]).name: o for o in man["outputs"]}
    missing = [n for n in (SCORE_CONDITIONS, *SCORE_ARRAYS) if n not in outs]
    if missing:
        raise ConfigError(f"{cell_dir}: manifest lacks {missing}")
    arrays = {}
    for name in SCORE_ARRAYS:
        path = Path(outs[name]["path"])
        if not path.exists():
            raise ConfigError(
                f"{path} ({outs[name]['location']}) is not readable here"
            )
        arrays[name] = load_npy(path, outs[name]["sha256"])
    text = Path(outs[SCORE_CONDITIONS]["path"]).read_text()
    return ScoreCell(
        path=cell_dir,
        conditions=[json.loads(x) for x in text.splitlines() if x.strip()],
        arrays=arrays,
        identity_sha256=_sha256_json(man["run_identity"]),
        outputs={n: o["sha256"] for n, o in outs.items()},
    )


def select_jobs(cells: Sequence[ScoreCell], p: Mapping[str, Any]) -> list[Job]:
    """Return this shard's verification jobs.

    Single messages: identity prefixes at grid lengths (and at the natural
    length with `include_full`) and transformed messages. With
    `max(session_k) > 1`: the first k full messages of each session.
    Optional `classes` / `models` (generator keys) restrict the
    conditions; empty or absent keeps all.
    """
    transforms = set(p["transforms"])
    grid = set(p["lengths"])
    session_k = sorted(set(p["session_k"]))
    classes, models = p.get("classes"), p.get("models")
    jobs: list[Job] = []
    for ci, cell in enumerate(cells):
        rows = [
            r
            for r in cell.conditions
            if r["applicable"]
            and r["transform"] in transforms
            and (not classes or r["content_class"] in classes)
            and (not models or r["model_key"] in models)
            and shard_of(r["session_id"] or r["trial_id"], p["n_shards"])
            == p["shard"]
        ]
        if session_k[-1] > 1:
            sessions: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for r in rows:
                if (
                    r["session_id"]
                    and r["is_full"]
                    and r["transform"] == IDENTITY
                ):
                    sessions[r["session_id"]].append(r)
            for sid in sorted(sessions):
                msgs = sorted(sessions[sid], key=lambda r: r["turn_idx"])
                jobs += [
                    Job(ci, tuple(msgs[:k]), k)
                    for k in session_k
                    if k <= len(msgs)
                ]
            continue
        for r in rows:
            keep = r["transform"] != IDENTITY or r["length"] in grid
            keep = keep or (r["is_full"] and bool(p["include_full"]))
            if keep:
                jobs.append(Job(ci, (r,), 1))
    return jobs


def _messages(
    cell: ScoreCell, rows: Sequence[Mapping[str, Any]], stat: Statistic
) -> tuple[list[np.ndarray], list[ScoringInputs] | None]:
    a = cell.arrays
    off = a["seq_offsets.npy"]
    toks, scoring = [], []
    for r in rows:
        lo = int(off[r["seq"]])
        hi = lo + int(r["n_observed"])
        if hi > int(off[r["seq"] + 1]):
            raise ConfigError(f"{cell.path}: condition overruns its sequence")
        toks.append(np.asarray(a["ids.npy"][lo:hi], dtype=np.int64))
        if stat is Statistic.LR:
            scoring.append(ScoringInputs(np.asarray(a["p_obs.npy"][lo:hi])))
        elif stat is not Statistic.TEXT:
            scoring.append(
                ScoringInputs(
                    np.asarray(a["p_obs.npy"][lo:hi]),
                    np.asarray(a["top_ids.npy"][lo:hi]),
                    np.asarray(a["top_p.npy"][lo:hi]),
                )
            )
    return toks, None if stat is Statistic.TEXT else scoring


def _check_session(rows: Sequence[Mapping[str, Any]]) -> None:
    fields = ("true_record", "keyset", "nonce_scope", "watermarked")
    for f in fields:
        if len({json.dumps(r[f]) for r in rows}) != 1:
            raise ConfigError(f"session {rows[0]['session_id']}: {f} differs")


def _record(
    job: Job,
    res: Any,
    n_records: int,
    stat: Statistic,
    ppw: PPWParams,
    p: Mapping[str, Any],
    wall_ms: float,
) -> dict[str, Any]:
    rows, r0 = job.rows, job.rows[0]
    family, size = model_family_size(r0["hub_id"])
    session = max(p["session_k"]) > 1
    length = sum(int(r["length"]) for r in rows)
    nonces = [r["nonce_P"] for r in rows]
    return {
        "experiment": f"scale-{p['axis']}",
        "regime": REGIME,
        "cell": {
            "length": length,
            "transform": r0["transform"],
            "N": n_records,
            "statistic": stat.value,
            "scorer": r0["scorer_key"],
            "session_k": job.session_k,
        },
        "trial": r0["session_id"] if session else r0["trial_id"],
        "keyset": r0["keyset"],
        "true_record": r0["true_record"],
        "nonce_P": nonces if session else nonces[0],
        "nonce_O": [r["nonce_O"] for r in rows] if session else r0["nonce_O"],
        "nonce_scope": r0["nonce_scope"],
        "n_tokens": length,
        "n_observed": sum(int(r["n_observed"]) for r in rows),
        "n_chars": sum(int(r["n_chars"]) for r in rows),
        **decision_fields(res, r0["true_record"], ppw.K),
        "scan": bool(p["scan"]),
        "wall_ms": wall_ms,
        "threads": p["threads"],
        "model": r0["model_key"],
        "family": family,
        "size": size,
        "temperature": r0["temperature"],
        "content_class": r0["content_class"],
        "prompt_id": r0["prompt_id"],
        "watermarked": r0["watermarked"],
        "N": n_records,
        "transform": r0["transform"],
        "statistic": stat.value,
        "scorer": r0["scorer_key"],
        "scorer_revision": r0["scorer_revision"],
        "engine": r0["engine"],
        "length": length,
        "is_full": all(r["is_full"] for r in rows),
        "session_k": job.session_k,
    }


def verify_jobs(
    jobs: Sequence[Job],
    cells: Sequence[ScoreCell],
    ppw: PPWParams,
    master_seed: bytes,
    p: Mapping[str, Any],
    special_ids: Mapping[str, frozenset[int]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Verify every job under every DB size and statistic.

    Returns:
        (per-trial records, per-key-set index build stats).
    """
    role = Role(p["owner_role"])
    sizes = check_db_sizes(p["n_records"])
    stats = [Statistic(s) for s in p["statistics"]]
    by_keyset: dict[int, list[Job]] = defaultdict(list)
    for job in jobs:
        by_keyset[int(job.rows[0]["keyset"])].append(job)
    records: list[dict[str, Any]] = []
    index_stats: list[dict[str, Any]] = []
    for ks in sorted(by_keyset):
        keys = keyset_keyring(master_seed, ks, role)
        org = org_verifier(
            OrgMode.SHARED,
            keyset_org_root(master_seed, ks, ROLE_ORG[role]),
            list(range(ppw.epochs_searched)),
        )
        t0 = time.perf_counter()
        dixs: dict[int, DecodeIndex] = nested_indexes(keys, ppw, sizes)
        index_stats.append(
            {
                "keyset": ks,
                "build_s": time.perf_counter() - t0,
                "nbytes": {str(n): index_nbytes(d) for n, d in dixs.items()},
            }
        )
        for job in by_keyset[ks]:
            rows = job.rows
            if job.session_k > 1:
                _check_session(rows)
            trial_ppw = dataclasses.replace(
                ppw, nonce_scope=rows[0]["nonce_scope"]
            )
            cell = cells[job.cell]
            for stat in stats:
                toks, scoring = _messages(cell, rows, stat)
                for n in sizes:
                    t1 = time.perf_counter()
                    res = verify_artifact(
                        toks,
                        keys,
                        trial_ppw,
                        stat,
                        scoring=scoring,
                        index=dixs[n],
                        org=org,
                        scan=bool(p["scan"]),
                        special_ids=special_ids[rows[0]["model_key"]],
                        method=p["decode_method"],
                    )
                    wall = 1e3 * (time.perf_counter() - t1)
                    records.append(_record(job, res, n, stat, ppw, p, wall))
        logger.info("keyset {}: {} records so far", ks, len(records))
    return records, index_stats


def _check_params(cells: Sequence[ScoreCell], p: Mapping[str, Any]) -> None:
    axis = varying_axis(
        {
            "transforms": p["transforms"],
            "n_records": p["n_records"],
            "statistics": p["statistics"],
            "session_k": p["session_k"],
        }
    )
    if axis is not None and p["axis"] != axis:
        raise ConfigError(f"axis={p['axis']!r} but {axis} varies")
    if p["lengths"]:
        check_grid(p["lengths"], "lengths")
    elif not p["include_full"]:
        raise ConfigError("empty lengths need include_full (natural only)")
    check_grid(sorted(set(p["session_k"])), "session_k")
    sizes = check_db_sizes(p["n_records"])
    if not 0 <= p["shard"] < p["n_shards"]:
        raise ConfigError(f"shard {p['shard']} outside [0, {p['n_shards']})")
    seen: set[tuple[str, str, str, int]] = set()
    for cell in cells:
        for r in cell.conditions:
            key = (r["scorer_key"], r["trial_id"], r["transform"], r["length"])
            if key in seen:
                raise ConfigError(f"condition {key} appears twice")
            seen.add(key)
            if r["watermarked"] and r["true_record"] >= sizes[0]:
                raise ConfigError(
                    f"true record {r['true_record']} of {r['trial_id']} is "
                    f"not in the smallest DB (N={sizes[0]})"
                )


def run_identity(
    cells: Sequence[ScoreCell], ppw: PPWParams, p: Mapping[str, Any]
) -> dict[str, Any]:
    """Everything that changes this cell's records."""
    skip = ("score_cells", "master_seed", "ppw")
    return {
        "classes": p.get("classes"),
        "models": p.get("models"),
        "score_cells": [
            {
                "dir": str(c.path),
                "identity_sha256": c.identity_sha256,
                "outputs": c.outputs,
            }
            for c in cells
        ],
        "master_seed_sha256": hashlib.sha256(
            bytes.fromhex(p["master_seed"])
        ).hexdigest(),
        "ppw": dataclasses.asdict(ppw),
        **{k: p[k] for k in PARAMS if k not in skip},
    }


def _metrics(
    records: Sequence[dict[str, Any]], p: Mapping[str, Any]
) -> dict[str, Any]:
    grid = set(p["lengths"])
    curve = [
        r
        for r in records
        if r["session_k"] == 1
        and r["transform"] == IDENTITY
        and r["length"] in grid
    ]
    natural = [r for r in records if r["is_full"]]
    single = [
        r for r in records if r["session_k"] == 1 and r["transform"] == IDENTITY
    ]
    tta = {
        mode: tokens_to_accept_summary(
            single, SUMMARY_BY, stable=mode == "n_stable", n_boot=p["n_boot"]
        )
        for mode in ("n_first", "n_stable")
    }
    return {
        "n_records": len(records),
        "misattributions": sum(bool(r["misattribution"]) for r in records),
        "curves": summary_curves(curve, (*SUMMARY_BY, "length")),
        "natural": summary_curves(natural, SUMMARY_BY),
        "tokens_to_accept": tta,
        "latency": latency_summary(
            curve or records, ("N", "statistic", "threads", "length")
        ),
    }


def run(cfg: CellConfig) -> None:
    """Verify this shard's conditions; records, metrics, manifest last.

    Cell params: `models_file`, `score_cells` (score cell or stage dirs,
    relative to the run-set root; a stage means all its cells), `axis`
    (label; must name the one varying list), `transforms`, `lengths`
    (empty with `include_full`: natural length only), `include_full`,
    `n_records` (nested DB sizes), `statistics`, `session_k`, `scan`,
    `threads`, `shard`, `n_shards`, `master_seed` (64 hex), `owner_role`,
    `ppw` (PPWParams overrides of the spec), `decode_method`, `n_boot`;
    optional `classes` and `models` filters; optional `variants` (named
    presets of the params above) with the selected `variant`.

    Raises:
        ConfigError: Missing or inconsistent params or inputs.
    """
    if cfg.paths is None:
        raise ConfigError("cell has no output paths")
    p = with_variant(cfg.params)
    missing = [k for k in PARAMS if k not in p]
    if missing:
        raise ConfigError(f"ppw_scale_verify params missing {missing}")
    try:
        ppw = PPWParams(**p["ppw"])
        master = bytes.fromhex(p["master_seed"])
        Role(p["owner_role"])
        for s in p["statistics"]:
            Statistic(s)
    except (TypeError, ValueError) as err:
        raise ConfigError(
            f"invalid ppw, master_seed, role or statistic: {err}"
        ) from err
    if len(master) != 32:
        raise ConfigError("master_seed must be 32 bytes (64 hex)")
    root = cfg.paths.cell_nfs.parents[1]
    cells = [load_score_cell(d) for d in resolve_cells(root, p["score_cells"])]
    try:
        _check_params(cells, p)
    except ValueError as err:
        raise ConfigError(str(err)) from err
    ident = run_identity(cells, ppw, p)
    nfs = cfg.paths.cell_nfs
    if check_identity(nfs, ident):
        logger.info("cell {} already done; skip", cfg.cell_id)
        return
    registry = load_registry(ROOT / p["models_file"])
    unknown = {r["model_key"] for c in cells for r in c.conditions} - set(
        registry
    )
    if unknown:
        raise ConfigError(f"models {sorted(unknown)} not in the registry")
    special = {k: frozenset(e.eos_ids) for k, e in registry.items()}
    jobs = select_jobs(cells, p)
    load0 = os.getloadavg()
    t0 = time.monotonic()
    with threadpool_limits(limits=int(p["threads"])):
        records, index_stats = verify_jobs(jobs, cells, ppw, master, p, special)
    elapsed = time.monotonic() - t0
    nfs.mkdir(parents=True, exist_ok=True)
    trials_path = nfs / TRIALS
    write_jsonl(trials_path, records)
    metrics = {
        **_metrics(records, p),
        "n_jobs": len(jobs),
        "index": index_stats,
        "elapsed_s": round(elapsed, 2),
        "threads": p["threads"],
        "loadavg_start": load0,
        "loadavg_end": os.getloadavg(),
        "cpu_count": os.cpu_count(),
        "node": os.environ.get("LAB_NODE", socket.gethostname()),
    }
    metrics_path = nfs / "metrics.json"
    atomic_write_json(metrics_path, metrics)
    write_manifest(
        nfs,
        cfg,
        ident,
        [trials_path, metrics_path],
        inputs={str(c.path): c.outputs for c in cells},
    )
    logger.info(
        "cell {} done: {} jobs, {} records, {} misattributions",
        cfg.cell_id,
        len(jobs),
        len(records),
        metrics["misattributions"],
    )
