"""PPW scaling stage: pooled summary, evidence law fit and viability verdict.

Reads done verify cells (`trials.jsonl`), score cells with token stats
(`token_stats.jsonl`) and throughput cells (`metrics.json`) of a run-set,
pools the shards and writes one summary (SCL §5, §9; PREREG
`20261007_ppw-scale`):

- decision curves per verification axis with Wilson / Clopper-Pearson CIs
  (`ppw.scaling.summary_curves`, per experiment);
- tokens-to-accept (n_first, n_stable) per (model, T, class) for the
  configured (statistic, N) pairs, prompt-cluster bootstrap CIs;
- expected evidence d_bar = mean(H - 1 + sum p^2) and kappa per (model, T,
  class) from the generator's own distributions (critic decision 12);
- the tokens-to-accept law calibrated on the reference cell and its
  predictions for every other cell (S-H1);
- the pre-registered viability verdict and its secondary criteria;
- optional smoke gates (e.g. the processor parity check: the text-only
  AI layer, which needs no scorer, detects every watermarked message, so
  the vLLM processor races bit-exactly like `ppw.sampler`); a failed gate
  exits 2 after `metrics.json` is written, without a manifest.

A verification repeated by several axis cells (e.g. the spec arm at
natural length) is counted once, except in its experiments' curves.
With `params.wandb` the headline table and the verdict go to W&B (track
`ppw-scaling`).
"""

from __future__ import annotations

import dataclasses
import json
import math
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from loguru import logger

from pipelines.ppw_scale_verify import TRIALS, resolve_cells
from senior_design_ai_safety.config import CellConfig, ConfigError
from senior_design_ai_safety.ppw.params import PPWParams
from senior_design_ai_safety.ppw.scaling import (
    IDENTITY,
    TOKEN_STATS,
    check_gates,
    evidence_summary,
    law_fit,
    model_family_size,
    summary_curves,
    tokens_to_accept_summary,
    viability,
)
from senior_design_ai_safety.utils.run_io import (
    MANIFEST,
    atomic_write_json,
    cell_is_done,
    check_identity,
    sha256_file,
    write_manifest,
)
from senior_design_ai_safety.utils.wandb_io import wandb_run

TRACK = "ppw-scaling"
BENCH_ROWS = "bench_throughput.jsonl"
PARAMS = (
    "verify_cells",
    "score_cells",
    "bench_cells",
    "ppw",
    "spec",
    "tta",
    "law",
    "criteria",
    "recovery_lengths",
    "n_boot",
    "seed",
)
CURVE_BY = (
    "model",
    "temperature",
    "content_class",
    "nonce_scope",
    "transform",
    "N",
    "statistic",
    "scorer",
    "session_k",
    "length",
)
CELL_BY = ("model", "temperature", "content_class")
KEEP = frozenset(
    {
        "experiment",
        "trial",
        "prompt_id",
        "model",
        "size",
        "family",
        "temperature",
        "content_class",
        "watermarked",
        "nonce_scope",
        "transform",
        "length",
        "is_full",
        "N",
        "statistic",
        "scorer",
        "session_k",
        "n_tokens",
        "scored",
        "ai_logp",
        "ai_detect",
        "org_logp",
        "org_detect",
        "priv_status",
        "priv_auth",
        "priv_correct",
        "misattribution",
        "log_B_FA",
        "timings_ms",
        "threads",
    }
)
_DEDUP = (
    "trial",
    "scorer",
    "transform",
    "length",
    "N",
    "statistic",
    "session_k",
)


def _outputs(cell: Path) -> dict[str, dict[str, Any]]:
    if not cell_is_done(cell):
        raise ConfigError(f"{cell}: cell is not done")
    man = json.loads((cell / MANIFEST).read_text())
    return {Path(o["path"]).name: o for o in man["outputs"]}


def _read_checked(out: Mapping[str, Any]) -> str:
    path = Path(out["path"])
    if sha256_file(path) != out["sha256"]:
        raise ConfigError(f"{path}: sha256 differs from its manifest")
    return path.read_text()


def _jsonl(text: str) -> Iterable[dict[str, Any]]:
    return (json.loads(x) for x in text.splitlines() if x.strip())


def _key(r: Mapping[str, Any]) -> str:
    return json.dumps([r[k] for k in _DEDUP], default=str)


def load_records(cells: Sequence[Path]) -> tuple[list[dict], dict[str, str]]:
    """Read verify cells' records (hash-checked; fields in `KEEP`).

    A verification repeated within one experiment is kept once.

    Returns:
        Records and each cell's trials sha256.

    Raises:
        ConfigError: A cell is not done or has no trials file.
    """
    seen: set[str] = set()
    records, hashes = [], {}
    for cell in cells:
        out = _outputs(cell).get(TRIALS)
        if out is None:
            raise ConfigError(f"{cell}: no {TRIALS} in the manifest")
        hashes[str(cell)] = out["sha256"]
        for r in _jsonl(_read_checked(out)):
            key = r["experiment"] + _key(r)
            if key not in seen:
                seen.add(key)
                records.append({k: v for k, v in r.items() if k in KEEP})
    return records, hashes


def unique(records: Sequence[dict]) -> list[dict]:
    """Records with a verification repeated across experiments kept once."""
    seen: set[str] = set()
    out = []
    for r in records:
        key = _key(r)
        if key not in seen:
            seen.add(key)
            out.append(r)
    return out


def load_token_stats(cells: Sequence[Path]) -> tuple[list[dict], dict]:
    """Read the token stats of score cells that have them (hash-checked)."""
    rows, hashes = [], {}
    for cell in cells:
        out = _outputs(cell).get(TOKEN_STATS)
        if out is None:
            continue
        hashes[str(cell)] = out["sha256"]
        rows += list(_jsonl(_read_checked(out)))
    return rows, hashes


def load_bench(cells: Sequence[Path]) -> tuple[list[dict], list[dict], dict]:
    """Read throughput cells: serve comparisons (with model size), verify.

    Returns:
        (serve comparisons, verify-bench cells, metrics sha256 per cell).
    """
    comps, verify, hashes = [], [], {}
    for cell in cells:
        outs = _outputs(cell)
        hashes[str(cell)] = outs["metrics.json"]["sha256"]
        m = json.loads(_read_checked(outs["metrics.json"]))
        if m["kind"] == "verify":
            verify.append({"cell": str(cell), "cells": m["cells"]})
            continue
        first = next(_jsonl(_read_checked(outs[BENCH_ROWS])))
        _, size = model_family_size(first["hub_id"])
        comps += [
            {
                **c,
                "cell": str(cell),
                "model": first["model_key"],
                "size": size,
                "gpu_name": m["gpu_name"],
                "contended": m["contended"],
            }
            for c in m["comparisons"]
        ]
    return comps, verify, hashes


def _max_lengths(
    records: Sequence[Mapping[str, Any]], by: Sequence[str]
) -> dict[tuple, int]:
    out: dict[tuple, int] = {}
    for r in records:
        key = tuple(r[k] for k in by)
        out[key] = max(out.get(key, 0), int(r["length"]))
    return out


def tokens_to_accept(
    records: Sequence[Mapping[str, Any]],
    pairs: Sequence[Mapping[str, Any]],
    n_boot: int,
    seed: int,
) -> dict[str, list[dict[str, Any]]]:
    """n_first / n_stable per cell for each configured (statistic, N).

    Identity single-message records only; each row also carries the
    longest verified length of its group (censoring bound).
    """
    by = (*CELL_BY, "nonce_scope", "scorer", "statistic", "N")
    out: dict[str, list[dict[str, Any]]] = {"n_first": [], "n_stable": []}
    for pair in pairs:
        sel = [
            r
            for r in records
            if r["transform"] == IDENTITY
            and r["session_k"] == 1
            and r["statistic"] == pair["statistic"]
            and r["N"] == pair["N"]
        ]
        longest = _max_lengths(sel, by)
        for mode in out:
            rows = tokens_to_accept_summary(
                sel, by, stable=mode == "n_stable", n_boot=n_boot, seed=seed
            )
            out[mode] += [
                {**r, "max_length": longest[tuple(r[k] for k in by)]}
                for r in rows
            ]
    return out


def headline_table(
    evidence: Sequence[Mapping[str, Any]],
    tta: Sequence[Mapping[str, Any]],
    records: Sequence[Mapping[str, Any]],
    spec: Mapping[str, Any],
    lengths: Sequence[int],
) -> list[dict[str, Any]]:
    """Per (model, T, class): d_bar, H_bar, kappa, n_first, recovery@L.

    Spec arm (statistic, N, identity, k = 1, matched scorer, message-scope
    nonces) for tokens-to-accept and recovery.
    """
    ev = {tuple(r[k] for k in CELL_BY): r for r in evidence}
    first = {
        tuple(r[k] for k in CELL_BY): r["private"]
        for r in tta
        if r["statistic"] == spec["statistic"]
        and r["N"] == spec["N"]
        and r["scorer"] == r["model"]
        and r["nonce_scope"] == "message"
    }
    grid = set(lengths)
    sel = [
        r
        for r in records
        if r["transform"] == spec["transform"]
        and r["session_k"] == 1
        and r["statistic"] == spec["statistic"]
        and r["N"] == spec["N"]
        and r["scorer"] == r["model"]
        and r["length"] in grid
    ]
    rec = {
        (*(r[k] for k in CELL_BY), r["length"]): r["private_rate"]
        for r in summary_curves(sel, (*CELL_BY, "length"))
    }
    rows = []
    for key in sorted(set(ev) | set(first), key=lambda k: json.dumps(k)):
        e, f = ev.get(key, {}), first.get(key) or {}
        row = dict(zip(CELL_BY, key, strict=True))
        row |= {
            "d_bar_bits": e.get("d_bar_bits"),
            "H_bar": e.get("H_bar"),
            "kappa": e.get("kappa"),
            "frac_forced": e.get("frac_forced"),
            "n_first_median": f.get("median"),
            "n_first_frac_never": f.get("frac_never"),
        }
        for L in lengths:
            rate = rec.get((*key, L))
            row[f"recovery@{L}"] = None if rate is None else rate["value"]
        rows.append(row)
    return rows


def _check_params(p: Mapping[str, Any]) -> PPWParams:
    missing = [k for k in PARAMS if k not in p]
    if missing:
        raise ConfigError(f"ppw_scale_aggregate params missing {missing}")
    try:
        return PPWParams(**p["ppw"])
    except (TypeError, ValueError) as err:
        raise ConfigError(f"invalid ppw: {err}") from err


def _finite(obj: Any) -> Any:
    """JSON-safe copy: inf -> 'inf' (strict JSON, W&B)."""
    if isinstance(obj, float) and not math.isfinite(obj):
        return str(obj)
    if isinstance(obj, Mapping):
        return {k: _finite(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [_finite(v) for v in obj]
    return obj


def _log_wandb(
    cfg: CellConfig,
    table: Sequence[Mapping[str, Any]],
    summary: Mapping[str, Any],
) -> None:
    with wandb_run(cfg, TRACK) as run:
        if run is None:
            return
        import wandb

        cols = list(table[0]) if table else []
        data = [[_finite(r[c]) for c in cols] for r in table]
        run.log(
            {
                "scaling_summary": wandb.Table(
                    columns=cols, data=data, allow_mixed_types=True
                )
            }
        )
        run.summary.update(_finite(summary))


def run(cfg: CellConfig) -> None:
    """Aggregate one run-set's scaling cells; metrics, manifest last.

    Cell params: `verify_cells`, `score_cells`, `bench_cells` (cell or
    stage dirs relative to the run-set root; bench may be empty), `ppw`
    (PPWParams overrides of the spec), `spec` {N, statistic, transform},
    `tta` [{statistic, N}], `law` {reference {model, temperature,
    content_class}, statistics, decision, scan, factor}, `criteria`
    (`ppw.scaling.viability`), `recovery_lengths`, `n_boot`, `seed`;
    optional `gates` (`ppw.scaling.check_gates`) and `wandb`.

    Raises:
        ConfigError: Missing params, unfinished inputs, hash mismatches or
            a failed gate.
    """
    if cfg.paths is None:
        raise ConfigError("cell has no output paths")
    p = cfg.params
    ppw = _check_params(p)
    nfs = cfg.paths.cell_nfs
    root = nfs.parents[1]
    v_cells = resolve_cells(root, p["verify_cells"])
    s_cells = resolve_cells(root, p["score_cells"])
    b_cells = resolve_cells(root, p["bench_cells"]) if p["bench_cells"] else []
    per_experiment, v_hash = load_records(v_cells)
    records = unique(per_experiment)
    stats, s_hash = load_token_stats(s_cells)
    comps, bench_verify, b_hash = load_bench(b_cells)
    ident = {
        "inputs": {"verify": v_hash, "token_stats": s_hash, "bench": b_hash},
        "params": {k: v for k, v in p.items() if k != "wandb"},
    }
    if check_identity(nfs, ident):
        logger.info("cell {} already done; skip", cfg.cell_id)
        return
    if not records:
        raise ConfigError("no verification records")
    spec, law = p["spec"], p["law"]
    evidence = evidence_summary(stats, CELL_BY)
    tta = tokens_to_accept(records, p["tta"], p["n_boot"], p["seed"])
    matched = [
        r
        for r in tta["n_first"]
        if r["scorer"] == r["model"] and r["nonce_scope"] == "message"
    ]
    fits = {
        s: law_fit(
            matched,
            evidence,
            ppw,
            reference=law["reference"],
            statistic=s,
            n_records=spec["N"],
            scan=bool(law["scan"]),
            decision=law["decision"],
            factor=float(law["factor"]),
        )
        for s in law["statistics"]
    }
    verdict = viability(records, comps, spec, p["criteria"])
    gates = check_gates(records, p.get("gates") or [])
    experiments = sorted({r["experiment"] for r in per_experiment})
    curves = {
        e: summary_curves(
            [r for r in per_experiment if r["experiment"] == e], CURVE_BY
        )
        for e in experiments
    }
    table = headline_table(
        evidence, tta["n_first"], records, spec, p["recovery_lengths"]
    )
    metrics = {
        "n_records": len(records),
        "n_token_stats": len(stats),
        "verdict": verdict,
        "law": fits,
        "evidence": evidence,
        "tokens_to_accept": tta,
        "table": table,
        "curves": curves,
        "bench": {"serve": comps, "verify": bench_verify},
        "gates": gates,
        "ppw": dataclasses.asdict(ppw),
    }
    nfs.mkdir(parents=True, exist_ok=True)
    metrics_path = nfs / "metrics.json"
    atomic_write_json(metrics_path, _finite(metrics))
    failed = [g["name"] for g in gates if not g["passed"]]
    if failed:
        raise ConfigError(f"gates failed: {failed}; see {metrics_path}")
    _log_wandb(
        cfg,
        table,
        {
            "verdict": verdict["verdict"],
            **{
                f"criterion/{k}": v["status"]
                for k, v in verdict["primary"].items()
            },
            **{f"law/{s}/s_h1": f.get("s_h1") for s, f in fits.items()},
        },
    )
    inputs = {"verify": v_hash, "token_stats": s_hash, "bench": b_hash}
    write_manifest(nfs, cfg, ident, [metrics_path], inputs=inputs)
    logger.info(
        "cell {} done: {} records, verdict {}",
        cfg.cell_id,
        len(records),
        verdict["verdict"],
    )
