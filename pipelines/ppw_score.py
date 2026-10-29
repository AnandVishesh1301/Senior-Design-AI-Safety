"""PPW S5 real scoring: retokenized texts and matched-scorer p_hat.

GPU stage after realgen. A cell is (experiment, shard): for each of the
shard's generations (realgen cells of this run-set, source experiment
`generations`), every prefix length n and word-edit condition of the
experiment config, the first n generated tokens (trailing EOS dropped)
are decoded, edited (stage-independent seed, `ppw.realeval.edit_seed`)
and retokenized with the generator's tokenizer (experiments notes §2.5,
§5.2). Each distinct observed sequence is scored once per prefix by the
matched scorer (the generator's Hub id and revision): p_hat of the
observed token and, for match/dual, the top-k candidates
(`ppw_hf_io.score_texts`). Prefixes: `generic` (the registry's generic
user turn), `true` (the generation's prompt) and `empty` (empty user
turn, ablation). A clean prefix whose ids start the longest clean
prefix's ids reads that sequence's rows; otherwise it is rescored (spec
E7). Scores are cached in the cell by (prefix, observed ids), i.e. by
(text sha256, scorer id@rev, prefix id). Experiments without scored
verifiers store the ids only (prefix `none`, p_hat NaN).

Outputs follow the `ppw_scale_score` layout (`conditions.jsonl` + score
arrays; arrays go to the heavy dir above the light budget).
"""

from __future__ import annotations

import os
import socket
import tempfile
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import transformers
from loguru import logger
from transformers import AutoTokenizer

from pipelines.ppw_realverify import (
    DEFAULTS as VERIFY_DEFAULTS,
)
from pipelines.ppw_realverify import (
    load_experiment,
    load_generations,
    load_unigram,
    param,
    shard_generations,
    stage_cells,
)
from pipelines.ppw_scale_verify import write_jsonl
from senior_design_ai_safety.config import CellConfig, ConfigError
from senior_design_ai_safety.ppw import realeval as RE
from senior_design_ai_safety.ppw.edits import Unigram, WordEdits
from senior_design_ai_safety.ppw.scaling import (
    SCORE_ARRAYS,
    SCORE_CONDITIONS,
    assign_sequences,
    strip_trailing,
)
from senior_design_ai_safety.ppw_data_io import place_outputs, save_npy
from senior_design_ai_safety.ppw_hf_io import (
    ArtifactMismatchError,
    ModelEntry,
    PromptRecord,
    decode_text,
    generic_prefix_ids,
    load_model,
    load_prompts,
    model_entry,
    render_prompt_ids,
    score_texts,
    snapshot_dir,
)
from senior_design_ai_safety.utils.run_io import (
    atomic_write_json,
    check_identity,
    sha256_file,
    write_manifest,
)

ROOT = Path(__file__).resolve().parents[1]
PARAMS = (
    "experiment",
    "shard",
    "num_shards",
    "models_file",
    "prompts_file",
    "prompts_sha256",
    "top_k",
    "batch_size",
)
DEFAULTS = {**VERIFY_DEFAULTS, "device": "cuda"}


def generation_model(
    gens: Sequence[RE.RealGeneration], exp: RE.RealExperiment, models: Path
) -> ModelEntry:
    """Return the one generator (= matched scorer) of the shard.

    Raises:
        ConfigError: No or several generators, or one outside the
            experiment's models.
        ArtifactMismatchError: A generation's revision is not the
            registry's.
    """
    keys = {g.model_key for g in gens}
    if len(keys) != 1:
        raise ConfigError(f"need one generator per cell, got {sorted(keys)}")
    key = keys.pop()
    if key not in exp.models:
        raise ConfigError(f"generator {key} not in models {exp.models}")
    entry = model_entry(models, key)
    if entry.chat_prefix is None:
        raise ConfigError(f"{key} is a base model; the scorer needs a chat")
    bad = {g.model_revision for g in gens} - {entry.revision}
    if bad:
        raise ArtifactMismatchError(
            f"generations of {key}@{sorted(bad)}, registry {entry.revision}"
        )
    return entry


def load_tokenizer(entry: ModelEntry) -> Any:
    """Tokenizer of the pinned snapshot (ids-only cells; no model).

    Raises:
        ArtifactMismatchError: `len(tokenizer)` differs from the registry.
    """
    tok = AutoTokenizer.from_pretrained(snapshot_dir(entry))
    if len(tok) != entry.real_vocab_size:
        raise ArtifactMismatchError(f"{entry.key}: len(tokenizer) != registry")
    return tok


def prefix_key(kind: str, gen: RE.RealGeneration) -> str:
    """Return the cache id of a scoring prefix ('true:<prompt id>')."""
    if kind == "true":
        if gen.turn_idx:
            raise ConfigError(f"{gen.gen_id}: no true prefix for turn > 0")
        return f"true:{gen.prompt_id}"
    return kind


def prefix_ids(
    key: str,
    tok: Any,
    entry: ModelEntry,
    prompts: Mapping[str, PromptRecord] | None,
) -> list[int]:
    """Return the token ids of a scoring prefix (chat template applied).

    Raises:
        ConfigError: A true prefix without a prompt file entry.
    """
    if key == "generic":
        return generic_prefix_ids(tok, entry)
    if key == "empty":
        return render_prompt_ids(tok, entry, "")
    pid = key.removeprefix("true:")
    if prompts is None or pid not in prompts:
        raise ConfigError(f"prompt {pid!r} not in the prompt file")
    return render_prompt_ids(tok, entry, prompts[pid].prompt)


def build_conditions(
    gens: Sequence[RE.RealGeneration],
    tok: Any,
    entry: ModelEntry,
    exp: RE.RealExperiment,
    unigram: Unigram | None,
    run_set_id: str,
) -> list[tuple[RE.RealGeneration, RE.TextCondition]]:
    """Return every (generation, verified text) of the shard."""

    def decode(ids: Sequence[int]) -> str:
        return decode_text(tok, ids)

    def encode(text: str) -> list[int]:
        return tok(text, add_special_tokens=False)["input_ids"]

    out = []
    for g in gens:

        def edit(text: str, n: int, rate: float, g=g) -> WordEdits:
            seed = RE.edit_seed(run_set_id, exp.experiment, g.gen_id, n, rate)
            return RE.edit_text(text, rate, unigram, seed)

        conds = RE.text_conditions(
            g,
            decode,
            encode,
            edit if exp.edit_rates else None,
            eos_ids=entry.eos_ids,
            lengths=exp.lengths,
            edit_rates=exp.edit_rates,
        )
        out += [(g, c) for c in conds]
    return out


def score_plan(
    conds: Sequence[tuple[RE.RealGeneration, RE.TextCondition]],
    prefixes: Sequence[str],
) -> tuple[list[tuple[str, tuple[int, ...]]], list[list[dict[str, Any]]]]:
    """Map conditions x prefixes to distinct (prefix key, ids) rows.

    Returns:
        (scored sequences as (prefix key, ids), per condition one
        reference per prefix: prefix, prefix_key, seq, n_observed,
        reused).
    """
    seqs, refs = assign_sequences(
        [c.as_scaling() for _, c in conds], [1.0] * len(conds)
    )
    rows: list[tuple[str, tuple[int, ...]]] = []
    index: dict[tuple[str, int], int] = {}
    out = []
    for (g, _), (seq, n_obs) in zip(conds, refs, strict=True):
        per = []
        for kind in prefixes:
            key = prefix_key(kind, g)
            if (key, seq) not in index:
                index[(key, seq)] = len(rows)
                rows.append((key, seqs[seq][1]))
            per.append(
                {
                    "prefix": kind,
                    "prefix_key": key,
                    "seq": index[(key, seq)],
                    "n_observed": int(n_obs),
                    "reused": len(seqs[seq][1]) > n_obs,
                }
            )
        out.append(per)
    return rows, out


def score_rows(
    rows: Sequence[tuple[str, tuple[int, ...]]],
    model: Any,
    tok: Any,
    entry: ModelEntry,
    prompts: Mapping[str, PromptRecord] | None,
    *,
    top_k: int,
    keep_topk: bool,
    batch_size: int,
) -> tuple[list[tuple[np.ndarray, ...]], dict[str, list[int]]]:
    """Score each (prefix key, ids) row; `none` rows get NaN p_hat.

    Returns:
        (per row (p_obs, top_ids, top_p), prefix key -> prefix ids).
    """
    k = top_k if keep_topk else 0
    out: list[tuple[np.ndarray, ...] | None] = [None] * len(rows)
    groups: dict[str, list[int]] = {}
    for i, (key, _) in enumerate(rows):
        groups.setdefault(key, []).append(i)
    prefixes = {}
    for key, idx in groups.items():
        if key == RE.NO_PREFIX:
            for i in idx:
                n = len(rows[i][1])
                out[i] = (
                    np.full(n, np.nan),
                    np.zeros((n, 0), np.int64),
                    np.zeros((n, 0)),
                )
            continue
        prefixes[key] = prefix_ids(key, tok, entry, prompts)
        scores = score_texts(
            model,
            prefixes[key],
            [rows[i][1] for i in idx],
            top_k,
            real_vocab_size=entry.real_vocab_size,
            batch_size=batch_size,
        )
        for i, s in zip(idx, scores, strict=True):
            if s.p_obs.size and not (
                np.isfinite(s.p_obs).all() and s.p_obs.min() > 0
            ):
                raise FloatingPointError(f"row {i}: p_hat 0 or not finite")
            out[i] = (s.p_obs, s.topk_ids[:, :k], s.topk_probs[:, :k])
    return out, prefixes


def stage_arrays(
    staging: Path,
    rows: Sequence[tuple[str, tuple[int, ...]]],
    scores: Sequence[tuple[np.ndarray, ...]],
) -> list[Path]:
    """Write the score arrays (`scaling.SCORE_ARRAYS`) of the rows."""
    lens = [len(r[1]) for r in rows]
    offsets = np.concatenate([[0], np.cumsum(lens)]).astype(np.int64)
    k = scores[0][1].shape[1] if scores else 0
    arrays = {
        "ids.npy": np.fromiter(
            (x for r in rows for x in r[1]), np.int32, int(offsets[-1])
        ),
        "p_obs.npy": np.concatenate([s[0] for s in scores] or [np.zeros(0)]),
        "top_ids.npy": np.concatenate(
            [s[1] for s in scores] or [np.zeros((0, k))]
        ).astype(np.int32),
        "top_p.npy": np.concatenate(
            [s[2] for s in scores] or [np.zeros((0, k))]
        ).astype(np.float32),
        "seq_offsets.npy": offsets,
    }
    for name, a in arrays.items():
        save_npy(staging / name, a)
    return [staging / name for name in SCORE_ARRAYS]


def condition_rows(
    conds: Sequence[tuple[RE.RealGeneration, RE.TextCondition]],
    refs: Sequence[Sequence[Mapping[str, Any]]],
    exp: RE.RealExperiment,
    entry: ModelEntry,
) -> list[dict[str, Any]]:
    """Return the `conditions.jsonl` rows (one per condition and prefix)."""
    out = []
    for (g, c), per in zip(conds, refs, strict=True):
        out += [
            {
                "gen_id": g.gen_id,
                "trial": g.trial,
                "experiment": exp.experiment,
                "generations": exp.generations,
                "model_key": g.model_key,
                "scorer": f"{entry.key}@{entry.revision}",
                "scorer_hub_id": entry.hub_id,
                "n": c.n,
                "is_full": c.is_full,
                "edit": c.label,
                "edit_rate": c.edit_rate,
                "n_words": c.n_words,
                "n_edits": None if c.n_edits is None else list(c.n_edits),
                "text_sha256": c.text_sha256,
                "base_text": c.base_text,
                "n_chars": len(c.text),
                "roundtrip": c.roundtrip,
                **ref,
            }
            for ref in per
        ]
    return out


def condition_metrics(
    conds: Sequence[tuple[RE.RealGeneration, RE.TextCondition]],
    gens: Sequence[RE.RealGeneration],
    refs: Sequence[Sequence[Mapping[str, Any]]],
    exp: RE.RealExperiment,
    entry: ModelEntry,
) -> dict[str, Any]:
    """Round-trip and prefix-reuse rates of the clean conditions (E7)."""
    clean = [c for _, c in conds if c.edit_rate is None]
    lens = [len(strip_trailing(g.gen_token_ids, entry.eos_ids)) for g in gens]
    longest: dict[str, int] = {}
    for c in clean:
        longest[c.gen_id] = max(longest.get(c.gen_id, 0), c.n)
    shorter = [
        per[0]["reused"]
        for (_, c), per in zip(conds, refs, strict=True)
        if c.edit_rate is None and c.n < longest[c.gen_id]
    ]
    return {
        "n_conditions": len(conds),
        "n_short": {str(n): sum(L < n for L in lens) for n in exp.lengths},
        "roundtrip_conditions": len(clean),
        "roundtrip_rate": (
            sum(bool(c.roundtrip) for c in clean) / len(clean)
            if clean
            else None
        ),
        "prefix_reuse_conditions": len(shorter),
        "prefix_reuse_rate": sum(shorter) / len(shorter) if shorter else None,
    }


def _prompts(p: Mapping[str, Any]) -> tuple[dict[str, PromptRecord], str]:
    path = ROOT / p["prompts_file"]
    sha = sha256_file(path)
    if sha != p["prompts_sha256"]:
        raise ConfigError(f"{path}: sha256 {sha} != prompts_sha256")
    return {r.id: r for r in load_prompts(path)}, sha


def run_identity(
    exp_sha: str,
    gen_hashes: Mapping[str, str],
    entry: ModelEntry,
    unigram: Mapping[str, str] | None,
    p: Mapping[str, Any],
) -> dict[str, Any]:
    """Everything that changes this cell's ids, scores and rows."""
    return {
        "experiment_sha256": exp_sha,
        "generations_sha256": dict(gen_hashes),
        "model": asdict(entry),
        "unigram_sha256": None if unigram is None else unigram["sha256"],
        "device": p.get("device", DEFAULTS["device"]),
        "model_key": p.get("model_key"),
        **{k: p[k] for k in PARAMS},
    }


def run(cfg: CellConfig) -> None:
    """Retokenize and score one shard of an experiment; manifest last.

    Cell params: `PARAMS`, optional `DEFAULTS` overrides (`device`,
    stages, file names), `model_key` (score only that generator's texts,
    for experiments with several models) and `prep_run_set` + `prep_tree`
    for word-edit experiments.

    Raises:
        ConfigError: Bad params, configs or inputs.
        ArtifactMismatchError: Generations from another model revision.
    """
    if cfg.paths is None:
        raise ConfigError("cell has no output paths")
    p = cfg.params
    missing = [k for k in PARAMS if k not in p]
    if missing:
        raise ConfigError(f"ppw_score params missing {missing}")
    if int(p["top_k"]) < 1 or int(p["batch_size"]) < 1:
        raise ConfigError("top_k and batch_size must be >= 1")
    exp, exp_sha = load_experiment(
        ROOT / param(p, "experiments_dir") / f"{p['experiment']}.yaml"
    )
    if "regeneration" in exp.analyses:
        raise ConfigError(f"{exp.experiment} needs no scoring (regeneration)")
    nfs = cfg.paths.cell_nfs
    run_dir = nfs.parents[1]
    gen_cells = stage_cells(run_dir, param(p, "realgen_stage"), exp.generations)
    all_gens, gen_hashes = load_generations(gen_cells, param(p, "gen_file"))
    if p.get("model_key") is not None:
        all_gens = [g for g in all_gens if g.model_key == p["model_key"]]
    gens = shard_generations(all_gens, p["shard"], p["num_shards"])
    if not gens:
        raise ConfigError(f"shard {p['shard']} of {exp.experiment} is empty")
    entry = generation_model(gens, exp, ROOT / p["models_file"])
    unigram = uni_info = None
    if exp.edit_rates:
        unigram, uni_info = load_unigram(cfg.project, p)
    prompts = None
    if "true" in exp.score_prefixes:
        prompts, _ = _prompts(p)
        unknown = {g.prompt_id for g in gens} - set(prompts)
        if unknown:
            raise ConfigError(f"prompts {sorted(unknown)} not in the file")
    ident = run_identity(exp_sha, gen_hashes, entry, uni_info, p)
    if check_identity(nfs, ident):
        logger.info("cell {} already done; skip", cfg.cell_id)
        return
    device = p.get("device", DEFAULTS["device"])
    cuda = str(device).startswith("cuda")
    if exp.scored:
        if cuda and not torch.cuda.is_available():
            raise RuntimeError(f"device {device} requested, CUDA unavailable")
        model, tok = load_model(entry, device)
        if cuda:
            torch.cuda.reset_peak_memory_stats()
    else:
        model, tok = None, load_tokenizer(entry)
    t0 = time.monotonic()
    conds = build_conditions(gens, tok, entry, exp, unigram, cfg.run_set_id)
    rows, refs = score_plan(conds, exp.score_prefixes)
    t1 = time.monotonic()
    scores, prefixes = score_rows(
        rows,
        model,
        tok,
        entry,
        prompts,
        top_k=int(p["top_k"]),
        keep_topk=exp.needs_topk,
        batch_size=int(p["batch_size"]),
    )
    t2 = time.monotonic()
    nfs.mkdir(parents=True, exist_ok=True)
    stage_root = cfg.paths.cell_local or nfs
    stage_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=stage_root, prefix=".staging-") as tmp:
        staged = stage_arrays(Path(tmp), rows, scores)
        arrays = place_outputs(staged, nfs, cfg.paths.cell_local)
    cond_path = nfs / SCORE_CONDITIONS
    write_jsonl(cond_path, condition_rows(conds, refs, exp, entry))
    n_scored = int(sum(len(r[1]) for r in rows if r[0] != RE.NO_PREFIX))
    metrics = {
        "experiment": exp.experiment,
        "generations": exp.generations,
        "shard": p["shard"],
        "num_shards": p["num_shards"],
        "scorer": f"{entry.key}@{entry.revision}",
        "n_generations": len(gens),
        "n_trials": len({g.trial for g in gens}),
        "prefixes": list(exp.score_prefixes),
        "keep_topk": exp.needs_topk,
        **condition_metrics(conds, gens, refs, exp, entry),
        "n_sequences": len(rows),
        "tokens_scored": n_scored,
        "tokens_referenced": int(sum(r["n_observed"] for x in refs for r in x)),
        "prepare_s": round(t1 - t0, 2),
        "score_s": round(t2 - t1, 2),
        "arrays_dir": str(arrays[0].parent),
        "gpu": torch.cuda.get_device_name() if cuda and exp.scored else "cpu",
        "peak_mem_reserved_gib": (
            torch.cuda.max_memory_reserved() / 2**30
            if cuda and exp.scored
            else None
        ),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "node": os.environ.get("LAB_NODE", socket.gethostname()),
    }
    metrics_path = nfs / "metrics.json"
    atomic_write_json(metrics_path, metrics)
    write_manifest(
        nfs,
        cfg,
        ident,
        [cond_path, metrics_path, *arrays],
        inputs={
            "scorer": f"{entry.hub_id}@{entry.revision}",
            "experiment_sha256": exp_sha,
            "generations_sha256": dict(gen_hashes),
            "prompts_sha256": p["prompts_sha256"] if prompts else None,
            "generic_user": entry.generic_user,
            "prefix_ids": {
                k: v for k, v in prefixes.items() if not k.startswith("true:")
            },
            "unigram": uni_info,
        },
    )
    logger.info(
        "cell {} done: {} conditions, {} sequences, {} tokens scored",
        cfg.cell_id,
        len(conds),
        len(rows),
        n_scored,
    )
