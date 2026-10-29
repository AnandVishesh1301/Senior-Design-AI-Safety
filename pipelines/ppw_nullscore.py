"""PPW S6 null scoring: scorer p_hat of every null-passage token.

For each passage of the assigned studies and shard (the nullprep cell of the
same run-set), the matched scorer (`model_key`; Qwen2.5-0.5B-Instruct fp32
for PPW) gives p_hat of each observed token after the generic chat prefix
(`ppw_hf_io.generic_prefix_ids`). Studies in `topk_studies` (race-match: N3)
also keep the top-k candidate ids and probabilities per position. Workspace
notes `20261006_ppw_experiments.md` §2.2, §2.5, §3.2, E15 and
`20261006_engineering_vllm_hf.md` §10.3.

The stored passage ids are the verifier tokenization (nullprep) and are
scored as they are. Arrays go to the heavy dir, one folder per (study, L)
group, keyed by `row` (the passage's trial index in its group); a shard
holds one contiguous block of rows of every group. A partly run cell
restarts from scratch; a done cell with the same identity is skipped.
"""

from __future__ import annotations

import json
import os
import socket
import time
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import transformers
from loguru import logger

from senior_design_ai_safety import ppw_data_io as dio
from senior_design_ai_safety.config import CellConfig, ConfigError
from senior_design_ai_safety.ppw_hf_io import (
    ModelEntry,
    generic_prefix_ids,
    load_model,
    model_entry,
    score_texts,
)
from senior_design_ai_safety.utils.run_io import (
    MANIFEST,
    atomic_write_json,
    cell_is_done,
    check_identity,
    write_manifest,
)

ROOT = Path(__file__).resolve().parents[1]
SCORE_FORMAT_VERSION = 1
CHUNK_BATCHES = 16  # passages per score_texts call = batch_size * this
PARAMS = (
    "model_key",
    "models_file",
    "prep_cell",
    "studies",
    "topk_studies",
    "top_k",
    "shard",
    "num_shards",
    "batch_size",
)


def shard_rows(n: int, shard: int, num_shards: int) -> range:
    """Contiguous rows `[n*s//k, n*(s+1)//k)` of shard s of k."""
    return range(n * shard // num_shards, n * (shard + 1) // num_shards)


def prep_tables(
    prep_dir: Path, run_set_id: str, studies: Sequence[str]
) -> tuple[dict[str, Any], dict[str, tuple[Path, str]]]:
    """Done nullprep cell -> its manifest and `{study: (table, sha256)}`.

    Raises:
        ConfigError: The cell is not done, or a study's table is missing or
            not readable on this node.
        ArtifactMismatchError: The cell belongs to another run-set.
    """
    if not cell_is_done(prep_dir):
        raise ConfigError(f"{prep_dir}: nullprep cell is not done")
    man = json.loads((prep_dir / MANIFEST).read_text())
    if man["run_set_id"] != run_set_id:
        raise dio.ArtifactMismatchError(
            f"{prep_dir}: run_set_id {man['run_set_id']} != {run_set_id}"
        )
    outs = {Path(o["path"]).name: o for o in man["outputs"]}
    tables = {}
    for study in studies:
        out = outs.get(f"null_passages_{study}.parquet")
        if out is None:
            raise ConfigError(f"{prep_dir}: no passage table for {study}")
        path = Path(out["path"])
        if not path.exists():
            raise ConfigError(
                f"{path} ({out['location']}) is not readable here; run "
                "nullscore on the node that ran nullprep"
            )
        tables[study] = (path, out["sha256"])
    return man, tables


def check_scorer_tokenizer(entry: ModelEntry, prep: dict[str, Any]) -> None:
    """Raise unless the passages were tokenized by the scorer's tokenizer.

    Raises:
        ArtifactMismatchError: Repo, revision or vocabulary size differ.
    """
    tok = prep["inputs"]["tokenizer"]
    got = (tok["repo_id"], tok["revision"], tok["vocab_size"])
    want = (entry.hub_id, entry.revision, entry.real_vocab_size)
    if got != want:
        raise dio.ArtifactMismatchError(
            f"passages tokenized by {got}, scorer {entry.key} is {want}"
        )


def run_identity(
    cfg: CellConfig,
    entry: ModelEntry,
    prep: dict[str, Any],
    tables: dict[str, tuple[Path, str]],
) -> dict[str, Any]:
    """Everything that changes this cell's arrays or metrics."""
    p = cfg.params
    return {
        "score_format": SCORE_FORMAT_VERSION,
        "model": asdict(entry),
        "prep_run_identity": prep["run_identity"],
        "tables_sha256": {s: sha for s, (_, sha) in tables.items()},
        "device": p.get("device", "cuda"),
        **{k: p[k] for k in PARAMS if k not in ("models_file", "prep_cell")},
    }


def score_group(
    model: Any,
    prefix_ids: Sequence[int],
    token_ids: np.ndarray,
    *,
    top_k: int,
    keep_topk: bool,
    real_vocab_size: int,
    batch_size: int,
) -> tuple[dict[str, np.ndarray], float | None]:
    """Score equal-length passages after one prefix.

    Args:
        model: Scorer in eval mode.
        prefix_ids: Generic chat prefix ids.
        token_ids: int `[n, L]` observed ids.
        top_k: Candidates per position.
        keep_topk: Return the top-k ids and probabilities too.
        real_vocab_size: Real token ids are `0..real_vocab_size-1`.
        batch_size: Passages per forward pass.

    Returns:
        Arrays `p_obs` float64 `[n, L]` (and `topk_ids` int32, `topk_probs`
        float64, both `[n, L, top_k]`), plus the mean scorer entropy (nats;
        None if nothing was scored).

    Raises:
        FloatingPointError: A p_hat is zero or not finite.
    """
    n, length = token_ids.shape
    out = {"p_obs": np.empty((n, length))}
    if keep_topk:
        out["topk_ids"] = np.empty((n, length, top_k), dtype=np.int32)
        out["topk_probs"] = np.empty((n, length, top_k))
    ent_sum = 0.0
    step = batch_size * CHUNK_BATCHES
    for a in range(0, n, step):
        scores = score_texts(
            model,
            prefix_ids,
            token_ids[a : a + step].tolist(),
            top_k,
            real_vocab_size=real_vocab_size,
            batch_size=batch_size,
        )
        for i, s in enumerate(scores, a):
            out["p_obs"][i] = s.p_obs
            ent_sum += float(s.entropy.sum())
            if keep_topk:
                out["topk_ids"][i] = s.topk_ids
                out["topk_probs"][i] = s.topk_probs
    p = out["p_obs"]
    if not (np.isfinite(p).all() and (p > 0).all()):
        raise FloatingPointError(
            "p_hat of an observed token is 0 or not finite"
        )
    return out, ent_sum / p.size if p.size else None


def group_summary(
    arrays: dict[str, np.ndarray], token_ids: np.ndarray, entropy: float | None
) -> dict[str, Any]:
    """Light per-group metrics (log p_hat, entropy, top-k coverage)."""
    p = arrays["p_obs"]
    rows = arrays["row"]
    summary: dict[str, Any] = {
        "rows": [int(rows[0]), int(rows[-1]) + 1] if rows.size else [0, 0],
        "n": int(p.shape[0]),
        "tokens": int(p.size),
        "mean_log_p_obs": float(np.log(p).mean()) if p.size else None,
        "mean_entropy": entropy,
    }
    if "topk_ids" in arrays and p.size:
        hit = arrays["topk_ids"] == token_ids[..., None]
        summary["obs_in_topk"] = float(hit.any(-1).mean())
        summary["topk_mass_mean"] = float(arrays["topk_probs"].sum(-1).mean())
    return summary


def _validate(p: dict[str, Any]) -> None:
    missing = [k for k in PARAMS if k not in p]
    if missing:
        raise ConfigError(f"ppw_nullscore params missing {missing}")
    studies, topk = list(p["studies"]), list(p["topk_studies"])
    if not studies or len(set(studies)) != len(studies):
        raise ConfigError(f"studies must be non-empty and unique: {studies}")
    if not set(topk) <= set(studies):
        raise ConfigError(f"topk_studies {topk} not all in studies")
    if not 0 <= p["shard"] < p["num_shards"]:
        raise ConfigError(f"need 0 <= shard < num_shards, got {p['shard']}")
    if p["batch_size"] < 1 or p["top_k"] < 1:
        raise ConfigError("batch_size and top_k must be >= 1")


def run(cfg: CellConfig) -> None:
    """Score one shard of the null passages; arrays heavy, metrics light.

    Cell params: `PARAMS` plus optional `device` ('cuda'). `prep_cell` is
    the nullprep cell relative to this run-set's light dir
    (`cell_nfs/../..`, e.g. `nullprep/all`).

    Raises:
        ConfigError: Bad params, no heavy dir, a base (non-chat) scorer, or
            a missing, unfinished or unreadable nullprep cell.
        ArtifactMismatchError: Passages from another run-set or tokenizer,
            or ids outside the scorer's real vocabulary.
    """
    if cfg.paths is None or cfg.paths.cell_local is None:
        raise ConfigError(
            "ppw_nullscore needs a heavy dir (LAB_CELL_DIR_LOCAL)"
        )
    p = cfg.params
    _validate(p)
    entry = model_entry(ROOT / p["models_file"], p["model_key"])
    if entry.chat_prefix is None or p["top_k"] > entry.real_vocab_size:
        raise ConfigError(f"{entry.key}: need a chat model and top_k <= V")
    nfs = cfg.paths.cell_nfs
    prep_dir = nfs.parents[1] / p["prep_cell"]
    prep, tables = prep_tables(prep_dir, cfg.run_set_id, p["studies"])
    check_scorer_tokenizer(entry, prep)
    ident = run_identity(cfg, entry, prep, tables)
    if check_identity(nfs, ident):
        logger.info("cell {} already done; skip", cfg.cell_id)
        return
    groups = [
        g for s in p["studies"] for g in dio.read_passage_table(*tables[s])
    ]
    if any(
        g.token_ids.size and g.token_ids.max() >= entry.real_vocab_size
        for g in groups
    ):
        raise dio.ArtifactMismatchError("passage ids outside the real vocab")
    device = p.get("device", "cuda")
    cuda = device.startswith("cuda")
    if cuda and not torch.cuda.is_available():
        raise RuntimeError(f"device {device} requested but CUDA is unavailable")
    model, tokenizer = load_model(entry, device)
    prefix = generic_prefix_ids(tokenizer, entry)
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    t0 = time.monotonic()
    scores_dir = cfg.paths.cell_local / "scores"
    outputs: list[Path] = []
    summaries: dict[str, Any] = {}
    for g in groups:
        rows = shard_rows(len(g.files), p["shard"], p["num_shards"])
        ids = g.token_ids[rows.start : rows.stop]
        arrays, entropy = score_group(
            model,
            prefix,
            ids,
            top_k=p["top_k"],
            keep_topk=g.study in p["topk_studies"],
            real_vocab_size=entry.real_vocab_size,
            batch_size=p["batch_size"],
        )
        arrays = {"row": np.arange(rows.start, rows.stop), **arrays}
        name = f"{g.study}_L{g.length}"
        for key, arr in arrays.items():
            path = scores_dir / name / f"{key}.npy"
            dio.save_npy(path, arr)
            outputs.append(path)
        summaries[name] = group_summary(arrays, ids, entropy)
        logger.info("{}: {}", name, summaries[name])
    elapsed = time.monotonic() - t0
    n_tokens = sum(s["tokens"] for s in summaries.values())
    metrics = {
        "model_key": entry.key,
        "hub_id": entry.hub_id,
        "revision": entry.revision,
        "dtype": entry.dtype,
        "shard": p["shard"],
        "num_shards": p["num_shards"],
        "prefix_ids": prefix,
        "n_passages": sum(s["n"] for s in summaries.values()),
        "n_tokens": n_tokens,
        "groups": summaries,
        "scores_dir": str(scores_dir),
        "gpu": torch.cuda.get_device_name() if cuda else "cpu",
        "node": os.environ.get("LAB_NODE", socket.gethostname()),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "elapsed_s": round(elapsed, 1),
        "tokens_per_s": round(n_tokens / elapsed, 1) if elapsed else None,
        "peak_mem_reserved_gib": (
            torch.cuda.max_memory_reserved() / 2**30 if cuda else None
        ),
    }
    metrics_path = nfs / "metrics.json"
    atomic_write_json(metrics_path, metrics)
    write_manifest(
        nfs,
        cfg,
        ident,
        [metrics_path, *outputs],
        inputs={
            "model": entry.hub_id,
            "revision": entry.revision,
            "models_file": p["models_file"],
            "generic_user": entry.generic_user,
            "prefix_ids": prefix,
            "prep_cell": str(prep_dir),
            "prep_run_identity": prep["run_identity"],
            "passage_tables": {
                s: {"path": str(path), "sha256": sha}
                for s, (path, sha) in tables.items()
            },
        },
    )
    logger.info(
        "cell {} done: {} passages, {} tokens",
        cfg.cell_id,
        metrics["n_passages"],
        n_tokens,
    )
