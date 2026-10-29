"""PPW scaling stage: score generated texts under the generic prefix.

For every generation of one generator (the `ppw_scale_gen` cells) and every
verification condition (identity prefixes, transformed full messages), the
recipient text is decoded, transformed and retokenized with the scorer's
tokenizer, and each distinct observed sequence is scored once after the
generic verification prefix: p_hat of the observed token and the top-k
candidates (SCL §4.3, §4.7-4.8). Engines: HF teacher forcing on full
logits at the generation temperature (`ppw_hf_io.score_texts`; required
when T != 1, critic B8) or a processor-free vLLM server's
`prompt_logprobs` (raw T = 1 logprobs; `--max-logprobs top_k`).

With `token_stats` (HF, scorer = generator) each generation is also
teacher-forced after its own prompt at its temperature: the sampler's
distribution, whose entropy and collision mass give the expected
evidence d = H - 1 + sum p^2 per raced position (SCL §3.1, §5.4; critic
decision 12), written to `token_stats.jsonl`.
"""

from __future__ import annotations

import json
import os
import socket
import tempfile
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch
from loguru import logger
from transformers import AutoTokenizer

from pipelines.ppw_scale_verify import resolve_cells, write_jsonl
from senior_design_ai_safety.config import CellConfig, ConfigError
from senior_design_ai_safety.ppw.scaling import (
    SCORE_CONDITIONS,
    TOKEN_STATS,
    Condition,
    GenRecord,
    assign_sequences,
    build_conditions,
    evidence_summary,
    message_evidence,
    parse_gen_row,
    quote_partner,
    scored_mask,
    scores_from_prompt_logprobs,
    strip_trailing,
)
from senior_design_ai_safety.ppw_data_io import place_outputs, save_npy
from senior_design_ai_safety.ppw_hf_io import (
    ArtifactMismatchError,
    ModelEntry,
    decode_text,
    generic_prefix_ids,
    load_model,
    model_entry,
    score_texts,
    snapshot_dir,
)
from senior_design_ai_safety.serving_io import (
    post_json,
    process_tree_gpu_mib,
    vllm_server,
)
from senior_design_ai_safety.utils.run_io import (
    MANIFEST,
    atomic_write_json,
    cell_is_done,
    check_identity,
    sha256_file,
    write_manifest,
)

ROOT = Path(__file__).resolve().parents[1]
GEN_FILE = "generations.jsonl"
ENGINES = ("hf", "vllm")
PARAMS = (
    "models_file",
    "generator",
    "scorer",
    "gen_cells",
    "engine",
    "top_k",
    "transforms",
    "lengths",
    "include_full",
)
ENGINE_PARAMS = {
    "hf": ("batch_size", "device"),
    "vllm": ("tensor_parallel_size", "max_workers", "vllm_args"),
}


def nfs_root(cfg: CellConfig) -> Path:
    """Run-set root of a cell (`<root>/<stage>/<cell>`)."""
    return cfg.paths.cell_nfs.parents[1]


def check_shared_tokenizer(gen: ModelEntry, scorer: ModelEntry) -> None:
    """Raise unless the scorer can read the generator's token ids.

    Raises:
        ConfigError: Vocabulary, EOS or chat template differ.
    """
    fields = ("real_vocab_size", "eos_ids", "chat_prefix", "template_kwargs")
    diff = [f for f in fields if getattr(gen, f) != getattr(scorer, f)]
    if diff:
        raise ConfigError(
            f"scorer {scorer.key} does not share {gen.key}'s tokenizer: {diff}"
        )


def load_generations(
    cell_dirs: Sequence[Path], entry: ModelEntry
) -> tuple[list[GenRecord], dict[str, str], dict[str, list[int] | None]]:
    """Read the generations of done generation cells (hash-checked).

    Returns:
        The rows, the sha256 of each cell's generations file and each
        trial's prompt ids (the `prompt_ids` diagnostic; None if absent).

    Raises:
        ConfigError: A cell is not done, its file is not in the manifest,
            a row is invalid, comes from another model or repeats a trial.
    """
    rows: list[GenRecord] = []
    hashes: dict[str, str] = {}
    prompts: dict[str, list[int] | None] = {}
    for d in cell_dirs:
        path = d / GEN_FILE
        if not cell_is_done(d):
            raise ConfigError(f"{d}: generation cell is not done")
        outs = json.loads((d / MANIFEST).read_text())["outputs"]
        recorded = {Path(o["path"]).name: o["sha256"] for o in outs}
        hashes[str(d)] = sha256_file(path)
        if recorded.get(GEN_FILE) != hashes[str(d)]:
            raise ConfigError(f"{path} is not the manifest's {GEN_FILE}")
        for n, line in enumerate(path.read_text().splitlines(), 1):
            if not line.strip():
                continue
            try:
                raw = json.loads(line)
                rec = parse_gen_row(raw)
            except ValueError as err:
                raise ConfigError(f"{path}:{n}: {err}") from err
            if (rec.model_key, rec.model_revision) != (
                entry.key,
                entry.revision,
            ):
                raise ConfigError(
                    f"{path}:{n}: {rec.model_key}@{rec.model_revision} is "
                    f"not the generator {entry.key}@{entry.revision}"
                )
            rows.append(rec)
            prompts[rec.trial_id] = raw.get("prompt_ids")
    if len({r.trial_id for r in rows}) != len(rows):
        raise ConfigError("trial ids repeat across generation rows")
    return rows, hashes, prompts


def run_identity(
    cfg: CellConfig,
    gen: ModelEntry,
    scorer: ModelEntry,
    gen_hashes: dict[str, str],
) -> dict[str, Any]:
    """Everything that changes this cell's scores."""
    p = cfg.params
    keys = PARAMS[4:] + ENGINE_PARAMS[p["engine"]]
    return {
        "generator": asdict(gen),
        "scorer": asdict(scorer),
        "generations_sha256": gen_hashes,
        "temperature": p.get("temperature"),
        "token_stats": p.get("token_stats"),
        **{k: p[k] for k in keys if k != "device"},
    }


class _TemperedLM:
    """Causal LM whose logits are divided by T (scorer at T_gen)."""

    def __init__(self, model: Any, temperature: float) -> None:
        self._model = model
        self._t = temperature

    @property
    def device(self) -> torch.device:
        """The model device."""
        return self._model.device

    def __call__(self, **kwargs: Any) -> SimpleNamespace:
        out = self._model(**kwargs)
        return SimpleNamespace(logits=out.logits.float() / self._t)


def _load_tokenizer(entry: ModelEntry) -> Any:
    """Tokenizer of a pinned snapshot (vLLM path; no HF model)."""
    tok = AutoTokenizer.from_pretrained(snapshot_dir(entry))
    if len(tok) != entry.real_vocab_size:
        raise ArtifactMismatchError(
            f"{entry.key}: len(tokenizer) {len(tok)} != registry"
        )
    return tok


def _conditions(
    rows: Sequence[GenRecord], tok: Any, entry: ModelEntry, p: dict[str, Any]
) -> list[Condition]:
    def decode(ids: Sequence[int]) -> str:
        return decode_text(tok, ids)

    def encode(text: str) -> list[int]:
        return tok(text, add_special_tokens=False)["input_ids"]

    controls: dict[str, dict[str, GenRecord]] = {}
    for r in rows:
        if not r.watermarked:
            controls.setdefault(r.content_class, {})[r.trial_id] = r
    out: list[Condition] = []
    for r in rows:
        pool = controls.get(r.content_class, {})
        partner = quote_partner(r.trial_id, list(pool))
        other = None
        if partner is not None:
            other = decode(
                strip_trailing(pool[partner].gen_token_ids, entry.eos_ids)
            )
        out += build_conditions(
            r,
            decode,
            encode,
            eos_ids=entry.eos_ids,
            lengths=p["lengths"],
            include_full=bool(p["include_full"]),
            transforms=p["transforms"],
            other_text=other,
        )
    return out


def _score_hf(
    seqs: Sequence[tuple[float, tuple[int, ...]]],
    model: Any,
    tok: Any,
    entry: ModelEntry,
    p: dict[str, Any],
) -> tuple[list[tuple[np.ndarray, ...]], dict[str, Any]]:
    cuda = str(p["device"]).startswith("cuda")
    prefix = generic_prefix_ids(tok, entry)
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    out: list[tuple[np.ndarray, ...] | None] = [None] * len(seqs)
    for t in sorted({s[0] for s in seqs}):
        idx = [i for i, s in enumerate(seqs) if s[0] == t]
        lm = model if t == 1.0 else _TemperedLM(model, t)
        scores = score_texts(
            lm,
            prefix,
            [seqs[i][1] for i in idx],
            p["top_k"],
            real_vocab_size=entry.real_vocab_size,
            batch_size=p["batch_size"],
        )
        for i, s in zip(idx, scores, strict=True):
            out[i] = (s.p_obs, s.topk_ids, s.topk_probs)
    info = {
        "gpu": torch.cuda.get_device_name() if cuda else "cpu",
        "peak_mem_reserved_gib": (
            torch.cuda.max_memory_reserved() / 2**30 if cuda else None
        ),
        "prefix_len": len(prefix),
    }
    return out, info


def _token_stats(
    rows: Sequence[GenRecord],
    prompts: dict[str, list[int] | None],
    model: Any,
    entry: ModelEntry,
    opts: dict[str, Any],
    batch_size: int,
) -> list[dict[str, Any]]:
    """Expected evidence per generation under its own prompt and T.

    Generations sharing (T, prompt) are forced in one batch; per position
    H is exact over real ids and sum p^2 comes from the top `opts.top_k`.

    Raises:
        ConfigError: A generation row lacks its `prompt_ids`.
    """
    groups: dict[tuple[float, tuple[int, ...]], list[GenRecord]] = {}
    for r in rows:
        ids = prompts.get(r.trial_id)
        if not ids:
            raise ConfigError(f"{r.trial_id}: no prompt_ids for token_stats")
        groups.setdefault((r.temperature, tuple(ids)), []).append(r)
    out = []
    for (t, prompt), members in groups.items():
        gen = [strip_trailing(r.gen_token_ids, entry.eos_ids) for r in members]
        scores = score_texts(
            model if t == 1.0 else _TemperedLM(model, t),
            list(prompt),
            gen,
            int(opts["top_k"]),
            real_vocab_size=entry.real_vocab_size,
            batch_size=batch_size,
        )
        for r, ids, sc in zip(members, gen, scores, strict=True):
            ev = message_evidence(
                sc.entropy, sc.topk_probs, scored_mask(ids, int(opts["h"]))
            )
            out.append(
                {
                    "trial_id": r.trial_id,
                    "model": r.model_key,
                    "temperature": r.temperature,
                    "content_class": r.content_class,
                    "prompt_id": r.prompt_id,
                    "watermarked": r.watermarked,
                    "nonce_scope": r.nonce_scope,
                    "session_id": r.session_id,
                    "turn_idx": r.turn_idx,
                    **ev,
                }
            )
    return sorted(out, key=lambda x: x["trial_id"])


def _score_vllm(
    seqs: Sequence[tuple[float, tuple[int, ...]]],
    entry: ModelEntry,
    tok: Any,
    p: dict[str, Any],
    log_path: Path,
) -> tuple[list[tuple[np.ndarray, ...]], dict[str, Any]]:
    k, v = int(p["top_k"]), entry.real_vocab_size
    prefix = generic_prefix_ids(tok, entry)
    args = [
        "--max-logprobs",
        str(k),
        "--tensor-parallel-size",
        str(p["tensor_parallel_size"]),
        *(
            ["--disable-custom-all-reduce"]
            if int(p["tensor_parallel_size"]) > 1
            else []
        ),
        *p["vllm_args"],
    ]
    empty = (np.zeros(0), np.zeros((0, k), np.int64), np.zeros((0, k)))
    with vllm_server(
        entry.hub_id, entry.revision, log_path, extra_args=args
    ) as ep:

        def one(ids: tuple[int, ...]) -> tuple[np.ndarray, ...]:
            if not ids:
                return empty
            resp = post_json(
                ep,
                "/completions",
                {
                    "model": ep.model,
                    "prompt": [*prefix, *ids],
                    "max_tokens": 1,
                    "temperature": 0.0,
                    "prompt_logprobs": k,
                },
            )
            entries = resp["choices"][0]["prompt_logprobs"]
            return scores_from_prompt_logprobs(entries, len(prefix), ids, k, v)

        with ThreadPoolExecutor(max_workers=int(p["max_workers"])) as ex:
            out = list(ex.map(one, [s[1] for s in seqs]))
        mem = process_tree_gpu_mib(ep.pid)
    return out, {
        "server_gpu_mib": mem,
        "gpu_memory_utilization": ep.gpu_memory_utilization,
        "prefix_len": len(prefix),
    }


def _stage_arrays(
    staging: Path, scores: Sequence[tuple[np.ndarray, ...]], seqs: Sequence
) -> list[Path]:
    lens = [len(s[1]) for s in seqs]
    offsets = np.concatenate([[0], np.cumsum(lens)]).astype(np.int64)
    k = scores[0][1].shape[1] if scores else 0
    ids = np.fromiter((x for s in seqs for x in s[1]), np.int32, offsets[-1])
    arrays = {
        "ids.npy": ids,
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
        if name != "seq_offsets.npy" and a.shape[0] != offsets[-1]:
            raise ValueError(f"{name}: {a.shape[0]} rows, {offsets[-1]} tokens")
        save_npy(staging / name, a)
    return [staging / name for name in arrays]


def _condition_rows(
    conds: Sequence[Condition],
    refs: Sequence[tuple[int, int] | None],
    rows: Sequence[GenRecord],
    gen: ModelEntry,
    scorer: ModelEntry,
    engine: str,
) -> list[dict[str, Any]]:
    by_id = {r.trial_id: r for r in rows}
    out = []
    for c, ref in zip(conds, refs, strict=True):
        r = by_id[c.trial_id]
        meta = asdict(r)
        del meta["gen_token_ids"]
        out.append(
            {
                **meta,
                "hub_id": gen.hub_id,
                "scorer_key": scorer.key,
                "scorer_revision": scorer.revision,
                "engine": engine,
                "transform": c.transform,
                "length": c.length,
                "is_full": c.is_full,
                "n_chars": c.n_chars,
                "applicable": ref is not None,
                "seq": None if ref is None else ref[0],
                "n_observed": None if ref is None else ref[1],
            }
        )
    return out


def run(cfg: CellConfig) -> None:
    """Score one generator's conditions with one scorer; manifest last.

    Cell params: `models_file`, `generator`, `scorer` (registry keys;
    null or absent = the generator),
    `gen_cells` (generation cell or stage dirs, relative to the run-set
    root; a stage contributes its cells of `generator`, and of
    `temperature` when that param is set), `engine` ('hf' | 'vllm'),
    `top_k`, `transforms`, `lengths`, `include_full`; hf: `batch_size`,
    `device`; vllm: `tensor_parallel_size`, `max_workers`, `vllm_args`;
    optional `token_stats` {h, top_k} (hf, scorer = generator).

    Raises:
        ConfigError: Missing params, mismatched tokenizers or generator,
            unfinished inputs, T != 1 with the vLLM engine, or token_stats
            without HF or with a mismatched scorer.
    """
    if cfg.paths is None:
        raise ConfigError("cell has no output paths")
    p = dict(cfg.params)
    if p.get("scorer") is None:
        p["scorer"] = p.get("generator")
    engine = p.get("engine")
    if engine not in ENGINES:
        raise ConfigError(f"engine={engine!r} not in {ENGINES}")
    missing = [k for k in PARAMS + ENGINE_PARAMS[engine] if k not in p]
    if missing:
        raise ConfigError(f"ppw_scale_score params missing {missing}")
    models = ROOT / p["models_file"]
    gen = model_entry(models, p["generator"])
    scorer = model_entry(models, p["scorer"])
    check_shared_tokenizer(gen, scorer)
    stats_opts = p.get("token_stats")
    if stats_opts and (engine != "hf" or scorer.key != gen.key):
        raise ConfigError("token_stats need engine hf and scorer = generator")
    where = {"model_key": gen.key}
    if "temperature" in p:
        where["temperature"] = p["temperature"]
    gen_dirs = resolve_cells(nfs_root(cfg), p["gen_cells"], where)
    rows, gen_hashes, prompts = load_generations(gen_dirs, gen)
    if engine == "vllm" and any(r.temperature != 1.0 for r in rows):
        raise ConfigError("vLLM prompt_logprobs are T=1; score T!=1 with hf")
    ident = run_identity(cfg, gen, scorer, gen_hashes)
    nfs = cfg.paths.cell_nfs
    if check_identity(nfs, ident):
        logger.info("cell {} already done; skip", cfg.cell_id)
        return
    t0 = time.monotonic()
    if engine == "hf":
        cuda = str(p["device"]).startswith("cuda")
        if cuda and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable")
        model, tok = load_model(scorer, p["device"])
    else:
        model, tok = None, _load_tokenizer(scorer)
    conds = _conditions(rows, tok, gen, p)
    temps = {r.trial_id: r.temperature for r in rows}
    seqs, refs = assign_sequences(conds, [temps[c.trial_id] for c in conds])
    t1 = time.monotonic()
    if engine == "hf":
        scores, info = _score_hf(seqs, model, tok, scorer, p)
    else:
        log = nfs / "logs" / "vllm_score.log"
        scores, info = _score_vllm(seqs, scorer, tok, p, log)
    t2 = time.monotonic()
    nfs.mkdir(parents=True, exist_ok=True)
    extra: list[Path] = []
    evidence = None
    if stats_opts:
        stats = _token_stats(
            rows, prompts, model, scorer, stats_opts, int(p["batch_size"])
        )
        write_jsonl(nfs / TOKEN_STATS, stats)
        extra.append(nfs / TOKEN_STATS)
        evidence = evidence_summary(stats, ("content_class", "temperature"))
    t3 = time.monotonic()
    stage_root = cfg.paths.cell_local or nfs
    stage_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=stage_root, prefix=".staging-") as tmp:
        staged = _stage_arrays(Path(tmp), scores, seqs)
        arrays = place_outputs(staged, nfs, cfg.paths.cell_local)
    cond_path = nfs / SCORE_CONDITIONS
    write_jsonl(
        cond_path, _condition_rows(conds, refs, rows, gen, scorer, engine)
    )
    n_rows = int(sum(len(s[1]) for s in seqs))
    na: dict[str, int] = {}
    for c, ref in zip(conds, refs, strict=True):
        if ref is None:
            na[c.transform] = na.get(c.transform, 0) + 1
    metrics = {
        "generator": gen.key,
        "scorer": scorer.key,
        "engine": engine,
        "n_trials": len(rows),
        "n_conditions": len(conds),
        "not_applicable": na,
        "n_sequences": len(seqs),
        "tokens_scored": n_rows,
        "tokens_referenced": int(sum(r[1] for r in refs if r is not None)),
        "prepare_s": round(t1 - t0, 2),
        "score_s": round(t2 - t1, 2),
        "tokens_per_s": n_rows / (t2 - t1) if t2 > t1 else None,
        "arrays_dir": str(arrays[0].parent),
        "node": os.environ.get("LAB_NODE", socket.gethostname()),
        "evidence": evidence,
        "token_stats_s": round(t3 - t2, 2),
        **info,
    }
    metrics_path = nfs / "metrics.json"
    atomic_write_json(metrics_path, metrics)
    write_manifest(
        nfs,
        cfg,
        ident,
        [cond_path, metrics_path, *extra, *arrays],
        inputs={
            "generator": f"{gen.hub_id}@{gen.revision}",
            "scorer": f"{scorer.hub_id}@{scorer.revision}",
            "generations_sha256": gen_hashes,
        },
    )
    logger.info(
        "cell {} done: {} conditions, {} sequences, {} tokens scored",
        cfg.cell_id,
        len(conds),
        len(seqs),
        n_rows,
    )
