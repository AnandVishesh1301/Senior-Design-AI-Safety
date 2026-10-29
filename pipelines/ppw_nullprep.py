"""PPW S0 null prep: pinned C4 shards -> disjoint passage tables + unigrams."""

from __future__ import annotations

import dataclasses
import tempfile
import time
from pathlib import Path

from loguru import logger

from senior_design_ai_safety.config import CellConfig, ConfigError
from senior_design_ai_safety.ppw_data_io import (
    count_unigrams,
    download_shards,
    load_null_corpus_config,
    load_tokenizer,
    place_outputs,
    scan_eligible,
    select_passages,
    write_passage_table,
    write_unigram_table,
)
from senior_design_ai_safety.utils.run_io import (
    atomic_write_json,
    check_identity,
    write_manifest,
)

REPO = Path(__file__).resolve().parents[1]


def run_identity(
    corpus_sha256: str, seed: int, max_per_group: int | None = None
) -> dict:
    """Everything that changes this cell's outputs (the cap only if set)."""
    ident = {"corpus_config_sha256": corpus_sha256, "seed": seed}
    if max_per_group is not None:
        ident["max_per_group"] = max_per_group
    return ident


def run(cfg: CellConfig) -> None:
    """Build the null passage tables and the word-unigram table.

    Cell params: `corpus_config` (path relative to the repo root),
    `seed` (assignment permutation) and optional `max_per_group` (smoke
    runs: at most this many passages per (study, L) group).

    Raises:
        ConfigError: Missing params, a pin mismatch, or too few eligible
            documents.
    """
    if cfg.paths is None:
        raise ConfigError("cell has no output paths")
    try:
        corpus_rel, seed = cfg.params["corpus_config"], int(cfg.params["seed"])
    except KeyError as err:
        raise ConfigError(f"ppw_nullprep needs param {err}") from err
    corpus, corpus_sha = load_null_corpus_config(REPO / corpus_rel)
    cap = cfg.params.get("max_per_group")
    if cap is not None:
        if type(cap) is not int or cap < 1:
            raise ConfigError(f"max_per_group must be an int >= 1: {cap!r}")
        corpus = dataclasses.replace(
            corpus,
            groups=tuple(
                dataclasses.replace(g, count=min(g.count, cap))
                for g in corpus.groups
            ),
        )
    ident = run_identity(corpus_sha, seed, cap)
    nfs = cfg.paths.cell_nfs
    if check_identity(nfs, ident):
        logger.info("cell {} already done; skip", cfg.cell_id)
        return
    t0 = time.monotonic()
    src = corpus.source
    passage_paths = download_shards(src, src.passage_files)
    unigram_paths = download_shards(src, src.unigram_files)
    tok, tok_hashes = load_tokenizer(corpus.tokenizer)
    docs = scan_eligible(
        passage_paths, tok, corpus.min_tokens, corpus.max_length
    )
    sets = select_passages(docs, corpus.groups, seed)
    unigrams = count_unigrams(unigram_paths.values())
    nfs.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=nfs, prefix=".staging-") as tmp:
        staged = [
            write_passage_table(
                Path(tmp) / f"null_passages_{study}.parquet",
                [s for s in sets if s.study == study],
            )
            for study in corpus.studies
        ]
        staged.append(
            write_unigram_table(Path(tmp) / "unigram_words.parquet", unigrams)
        )
        heavy = cfg.paths.cell_local
        outputs = place_outputs(
            staged, nfs / "results", heavy / "results" if heavy else None
        )
    assigned = [u for s in sets for u in s.urls]
    n_eligible = len(docs.files)
    metrics = {
        "scanned": dict(docs.scanned),
        "eligible": dict(docs.eligible),
        "eligible_total": n_eligible,
        "eligible_fraction": n_eligible / max(1, sum(docs.scanned.values())),
        "passages": {f"{s.study}/L{s.length}": len(s.files) for s in sets},
        "passages_total": len(assigned),
        "eligible_unassigned": n_eligible - len(assigned),
        "assigned_duplicate_urls": len(assigned) - len(set(assigned)),
        "unigram_types": len(unigrams.words),
        "unigram_tokens": int(unigrams.counts.sum()),
        "outputs_dir": str(outputs[0].parent),
        "outputs_bytes": sum(p.stat().st_size for p in outputs),
        "elapsed_s": round(time.monotonic() - t0, 1),
    }
    metrics_path = nfs / "metrics.json"
    atomic_write_json(metrics_path, metrics)
    write_manifest(
        nfs,
        cfg,
        ident,
        [*outputs, metrics_path],
        inputs={
            "corpus_config": {"path": str(corpus_rel), "sha256": corpus_sha},
            "dataset": {
                "repo_id": src.repo_id,
                "revision": src.revision,
                "files": {
                    f"{src.subdir}/{name}": sha
                    for name, sha in {
                        **src.passage_files,
                        **src.unigram_files,
                    }.items()
                },
            },
            "tokenizer": {
                "repo_id": corpus.tokenizer.repo_id,
                "revision": corpus.tokenizer.revision,
                "vocab_size": len(tok),
                "files_sha256": tok_hashes,
            },
        },
    )
    logger.info("cell {} done: {}", cfg.cell_id, metrics)
