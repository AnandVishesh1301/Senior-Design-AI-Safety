"""PPW S9 quality: oracle perplexity and distinct-2 of the E16 generations.

A cell is one oracle (`llama31_8b` primary, `mistral7b_v03` secondary;
replacements for the inaccessible Llama-3.2-1B, plan R5 / A2). Every E16
text of the realgen cells of this run-set (`ppw_gen_io` generations,
sha256-checked through the manifests) is scored by the base-model oracle
on `BOS + PROMPT + "\\n\\n" + RESPONSE` with the loss on the response
tokens only (A25; KGW App. A.2): PPL = exp(mean NLL). Per arm: geometric
mean over texts with a prompt-cluster bootstrap CI, the range over
samples (seeds), the prose-only (C1-C3) geometric mean, and the paired
ratio to the reference arm over prompts (`evalstats.geomean_ratio_ci`).
Distinct-2 is pooled over the arm's texts on whitespace words
(`evalstats.distinct_n`, Li et al.; A24) with a prompt-cluster bootstrap
CI; the per-text mean is reported too. Tilt arms report their lambda and
PPL ratio; with `tilt_targets` and two or more lambdas, the lambda
reaching each target ratio is interpolated (log ratio linear in lambda;
plan R4). Workspace notes `20261006_ppw_experiments.md` §3.1, §9 E16.
"""

from __future__ import annotations

import dataclasses
import json
import math
import os
import socket
import time
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
import transformers
from loguru import logger

from pipelines.ppw_replay import write_records
from senior_design_ai_safety.config import CellConfig, ConfigError
from senior_design_ai_safety.evalstats import (
    Estimate,
    distinct_n,
    geomean_ci,
    geomean_ratio_ci,
)
from senior_design_ai_safety.ppw_experiments_io import read_experiment
from senior_design_ai_safety.ppw_gen_io import (
    GenerationRecord,
    read_generations,
)
from senior_design_ai_safety.ppw_hf_io import (
    ArtifactMismatchError,
    ModelEntry,
    load_model,
    load_prompts,
    model_entry,
    score_texts,
)
from senior_design_ai_safety.serving_io import GpuContendedError
from senior_design_ai_safety.utils.run_io import (
    MANIFEST,
    atomic_write_json,
    cell_is_done,
    check_identity,
    sha256_file,
    write_manifest,
)

ROOT = Path(__file__).resolve().parents[1]
GEN_FILE = "generations.parquet"
PARAMS = ("oracle", "experiment")
DEFAULTS: Mapping[str, Any] = {
    "experiments_dir": "configs/ppw/experiments",
    "models_file": "configs/ppw/models.yaml",
    "gen_stage": "realgen",
    "reference_arm": "unwatermarked",
    "prose_classes": ["C1", "C2", "C3"],
    "tilt_targets": None,
    "n_boot": 2000,
    "seed": 0,
    "batch_size": 16,
    "device": "cuda",
}
SEPARATOR = "\n\n"
FP32_TINY = float(np.finfo(np.float32).tiny)


def param(p: Mapping[str, Any], key: str) -> Any:
    """Return a cell param or its default."""
    return p.get(key, DEFAULTS.get(key))


def gen_cells(
    run_dir: Path, stage: str | Sequence[str], experiment: str
) -> list[Path]:
    """Done generation cells of `experiment` in this run-set's stage(s).

    Raises:
        ConfigError: No such cell.
    """
    cells = []
    for name in [stage] if isinstance(stage, str) else stage:
        root = run_dir / name
        for d in sorted(root.iterdir()) if root.is_dir() else ():
            man = d / MANIFEST
            if not man.is_file():
                continue
            ident = _json(man)["run_identity"]
            if ident.get("experiment") == experiment and cell_is_done(d):
                cells.append(d)
    if not cells:
        raise ConfigError(f"{run_dir}/{stage}: no done {experiment} cell")
    return cells


def cuda_index(device: str) -> int:
    """CUDA ordinal of a device string; bare "cuda" is the first visible GPU."""
    index = torch.device(device).index
    return 0 if index is None else index


def load_on_budget(entry: ModelEntry, device: str) -> tuple[Any, Any]:
    """Load a pinned model, capped at the job's GPU budget (`LAB_GPU_MEM_GB`).

    Raises:
        GpuContendedError: Out of memory at load (other users' memory).
    """
    if device.startswith("cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError(f"device {device} requested but no CUDA")
        budget = os.environ.get("LAB_GPU_MEM_GB")
        if budget:
            index = cuda_index(device)
            total = torch.cuda.get_device_properties(index).total_memory
            frac = min(1.0, float(budget) * 2**30 / total)
            torch.cuda.set_per_process_memory_fraction(frac, index)
    try:
        return load_model(entry, device)
    except torch.cuda.OutOfMemoryError as err:
        raise GpuContendedError(f"model load: {err}") from err


def generation_prompts(path: Path, experiment: str) -> tuple[str, str]:
    """The `generation` prompts file and its pinned sha256 of a config.

    Raises:
        ConfigError: Wrong experiment or no generation prompts block.
    """
    exp, _, _ = read_experiment(path)
    gen = exp.generation
    if exp.experiment != experiment or not {
        "prompts_file",
        "prompts_sha256",
    } <= set(gen):
        raise ConfigError(f"{path}: no {experiment} generation prompts block")
    return str(gen["prompts_file"]), str(gen["prompts_sha256"])


def _json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def read_cell_generations(
    cell_dir: Path,
) -> tuple[list[GenerationRecord], str]:
    """Generation records of a cell, sha256-checked against its manifest.

    Raises:
        ConfigError: No generations output, or unreadable here.
        ArtifactMismatchError: The file differs from the manifest.
    """
    man = _json(cell_dir / MANIFEST)
    outs = {Path(o["path"]).name: o for o in man["outputs"]}
    out = outs.get(GEN_FILE)
    if out is None:
        raise ConfigError(f"{cell_dir}: no {GEN_FILE} output")
    path = Path(out["path"])
    if not path.is_file():
        raise ConfigError(f"{path} ({out['location']}) is not readable here")
    if sha256_file(path) != out["sha256"]:
        raise ArtifactMismatchError(f"{path}: sha256 differs from manifest")
    return read_generations(path), out["sha256"]


def oracle_prefix(tokenizer: Any, entry: ModelEntry, prompt: str) -> list[int]:
    """Ids of `BOS + prompt + "\\n\\n"` for a base-model oracle (A25)."""
    bos = tokenizer.bos_token_id
    if bos is None or entry.chat_prefix is not None or entry.bos_count != 1:
        raise ConfigError(f"{entry.key}: oracle must be a base model with BOS")
    ids = tokenizer(prompt + SEPARATOR, add_special_tokens=False)["input_ids"]
    return [bos, *ids]


def response_nll(p_obs: np.ndarray) -> tuple[float, int]:
    """Mean NLL (nats) of the response tokens and the fp32 underflows.

    Probabilities that underflowed to 0 in the oracle's fp32 softmax are
    floored at the smallest normal fp32 (counted, never silent).
    """
    p = np.asarray(p_obs, dtype=np.float64)
    if p.size == 0:
        raise ValueError("empty response")
    under = int((p <= 0).sum())
    return float(-np.log(np.maximum(p, FP32_TINY)).mean()), under


def score_oracle(
    model: Any,
    tokenizer: Any,
    entry: ModelEntry,
    prompts: Mapping[str, str],
    gens: Sequence[GenerationRecord],
    batch_size: int,
) -> list[dict[str, Any]]:
    """Per-text oracle NLL and PPL, one score pass per prompt.

    Returns:
        One row per generation with a non-empty response (`gen_index`,
        `n_oracle_tokens`, `nll`, `ppl`, `underflow`).
    """
    by_prompt: dict[str, list[int]] = defaultdict(list)
    for i, g in enumerate(gens):
        by_prompt[g.prompt_id].append(i)
    rows = []
    for pid in sorted(by_prompt):
        if pid not in prompts:
            raise ConfigError(f"prompt {pid} not in the prompts file")
        prefix = oracle_prefix(tokenizer, entry, prompts[pid])
        idx = [i for i in by_prompt[pid] if gens[i].text.strip()]
        resp = [
            tokenizer(gens[i].text, add_special_tokens=False)["input_ids"]
            for i in idx
        ]
        scores = score_texts(
            model,
            prefix,
            resp,
            1,
            real_vocab_size=entry.real_vocab_size,
            batch_size=batch_size,
        )
        for i, ids, s in zip(idx, resp, scores, strict=True):
            nll, under = response_nll(s.p_obs)
            rows.append(
                {
                    "gen_index": i,
                    "n_oracle_tokens": len(ids),
                    "nll": nll,
                    "ppl": math.exp(nll),
                    "underflow": under,
                }
            )
    return rows


def _bigrams(text: str) -> tuple[set[tuple[str, str]], int]:
    words = text.split()
    return set(zip(words, words[1:], strict=False)), len(words)


def distinct2_ci(
    texts: Sequence[str],
    clusters: Sequence[str],
    n_boot: int,
    seed: int,
    alpha: float = 0.05,
) -> Estimate:
    """Pooled distinct-2 with a cluster-bootstrap percentile CI.

    Point estimate = `evalstats.distinct_n(texts, 2)`; each replicate
    resamples clusters (prompts) with replacement: duplicated texts add
    words but no new bigrams.
    """
    grams = [_bigrams(t) for t in texts]
    point = distinct_n(texts, 2)
    labels = sorted(set(clusters))
    members: dict[str, list[int]] = defaultdict(list)
    for i, c in enumerate(clusters):
        members[c].append(i)
    if len(labels) < 2:
        return _point(point)
    rng = np.random.default_rng(seed)
    reps = np.empty(n_boot)
    for b in range(n_boot):
        draw = rng.integers(0, len(labels), size=len(labels))
        counts = np.bincount(draw, minlength=len(labels))
        pool: set[tuple[str, str]] = set()
        words = 0
        for lab, k in zip(labels, counts, strict=True):
            if k:
                for i in members[lab]:
                    pool |= grams[i][0]
                    words += k * grams[i][1]
        reps[b] = len(pool) / words if words else 0.0
    lo, hi = np.quantile(
        reps, [alpha / 2, 1 - alpha / 2], method="inverted_cdf"
    )
    return Estimate(point, float(lo), float(hi))


def _point(x: float) -> Estimate:
    return Estimate(x, x, x)


def _geomean(values: Sequence[float]) -> float:
    return float(np.exp(np.mean(np.log(values))))


def _est(e: Estimate) -> dict[str, float]:
    return {"value": e.value, "lo": e.lo, "hi": e.hi}


def _per_prompt_log_ppl(rows: Sequence[Mapping[str, Any]]) -> dict[str, float]:
    by: dict[str, list[float]] = defaultdict(list)
    for r in rows:
        by[r["trial"]].append(r["nll"])
    return {k: float(np.mean(v)) for k, v in by.items()}


def arm_summary(
    rows: Sequence[Mapping[str, Any]],
    texts: Sequence[str],
    prose: Sequence[str],
    n_boot: int,
    seed: int,
) -> dict[str, Any]:
    """Geometric-mean PPL, its sample range, prose PPL and distinct-2.

    Args:
        rows: Per-text records of one arm (`trial` = prompt id, `nll`,
            `cell.sample_index`, `content_class`).
        texts: Their texts, aligned with `rows`.
        prose: Prose classes.
        n_boot: Bootstrap replicates.
        seed: Bootstrap seed.

    Returns:
        JSON-able summary.
    """
    prompts = [r["trial"] for r in rows]
    ppl = [r["ppl"] for r in rows]
    by_sample: dict[int, list[int]] = defaultdict(list)
    for i, r in enumerate(rows):
        by_sample[int(r["cell"]["sample_index"])].append(i)
    if len(set(prompts)) >= 2:
        gm = geomean_ci(ppl, clusters=prompts, n_boot=n_boot, seed=seed)
    else:
        gm = _point(_geomean(ppl))
    samples = {
        str(s): _geomean([ppl[i] for i in idx])
        for s, idx in sorted(by_sample.items())
    }
    d2 = distinct2_ci(texts, prompts, n_boot, seed)
    d2_samples = {
        str(s): distinct_n([texts[i] for i in idx], 2)
        for s, idx in sorted(by_sample.items())
    }
    prose_ppl = [r["ppl"] for r in rows if r["content_class"] in prose]
    return {
        "n_texts": len(rows),
        "n_prompts": len(set(prompts)),
        "ppl": {
            **_est(gm),
            "range": [min(samples.values()), max(samples.values())],
        },
        "ppl_by_sample": samples,
        "ppl_prose": _geomean(prose_ppl) if prose_ppl else None,
        "distinct2": {
            **_est(d2),
            "range": [min(d2_samples.values()), max(d2_samples.values())],
        },
        "distinct2_by_sample": d2_samples,
        "distinct2_text_mean": float(
            np.mean([distinct_n([t], 2) for t in texts])
        ),
        "underflow_tokens": int(sum(r["underflow"] for r in rows)),
    }


def paired_ratio(
    arm: Sequence[Mapping[str, Any]],
    ref: Sequence[Mapping[str, Any]],
    n_boot: int,
    seed: int,
) -> dict[str, Any] | None:
    """Ratio of geometric-mean PPL (arm / reference), paired by prompt.

    Each prompt contributes exp(mean NLL over its samples) per arm.
    """
    a, b = _per_prompt_log_ppl(arm), _per_prompt_log_ppl(ref)
    common = sorted(set(a) & set(b))
    if len(common) < 2:
        return None
    est = geomean_ratio_ci(
        [math.exp(a[k]) for k in common],
        [math.exp(b[k]) for k in common],
        paired=True,
        n_boot=n_boot,
        seed=seed,
    )
    return {**_est(est), "n_prompts": len(common)}


def interpolate_lambda(
    points: Sequence[tuple[float, float]], target: float
) -> float | None:
    """Lambda where the PPL ratio reaches `target` (log ratio linear).

    Args:
        points: (lambda, ratio) pairs.
        target: Target ratio (> 0).

    Returns:
        The interpolated lambda, or None when no adjacent pair brackets
        the target.
    """
    pts = sorted(points)
    y_t = math.log(target)
    for (x0, r0), (x1, r1) in zip(pts, pts[1:], strict=False):
        y0, y1 = math.log(r0), math.log(r1)
        if (y0 - y_t) * (y1 - y_t) <= 0 and y0 != y1:
            return x0 + (y_t - y0) * (x1 - x0) / (y1 - y0)
    return None


def tilt_summary(
    ratios: Mapping[str, Mapping[str, Any] | None],
    lams: Mapping[str, float | None],
    targets: Mapping[str, float] | None,
) -> dict[str, Any]:
    """Lambda and PPL ratio of every tilt arm; interpolated lambdas."""
    arms = {
        a: {"lam": lams[a], "ratio": ratios.get(a)}
        for a in sorted(lams)
        if lams[a] is not None
    }
    pts = [
        (v["lam"], v["ratio"]["value"])
        for v in arms.values()
        if v["ratio"] is not None
    ]
    out: dict[str, Any] = {"arms": arms}
    if targets and len({x for x, _ in pts}) >= 2:
        out["lambda_for_target"] = {
            k: interpolate_lambda(pts, float(t)) for k, t in targets.items()
        }
    return out


def run_identity(
    cfg: CellConfig,
    entry: ModelEntry,
    exp_sha: str,
    prompts_sha: str,
    cells: Mapping[str, str],
) -> dict[str, Any]:
    """Everything that changes this cell's outputs."""
    p = cfg.params
    keep = (
        "experiment",
        "reference_arm",
        "prose_classes",
        "tilt_targets",
        "n_boot",
        "seed",
    )
    return {
        "stage": "quality",
        "oracle": {
            k: v
            for k, v in dataclasses.asdict(entry).items()
            if k != "generic_user"
        },
        "experiment_sha256": exp_sha,
        "prompts_sha256": prompts_sha,
        "generations": dict(cells),
        "separator": SEPARATOR,
        **{k: param(p, k) for k in keep},
    }


def run(cfg: CellConfig) -> None:
    """Score every E16 text under one oracle; summaries; manifest last.

    Cell params: `PARAMS` (`oracle` registry key, `experiment` E16) plus
    `DEFAULTS` overrides.

    Raises:
        ConfigError: Bad params, a chat (non-base) oracle, missing
            generations or prompts, or no reference arm.
        ArtifactMismatchError: A generation file or the prompts file
            differs from its pinned hash.
        GpuContendedError: The oracle does not fit next to other users.
    """
    if cfg.paths is None:
        raise ConfigError("ppw_quality needs cell paths")
    p = cfg.params
    missing = [k for k in PARAMS if k not in p]
    if missing:
        raise ConfigError(f"ppw_quality params missing {missing}")
    experiment = p["experiment"]
    exp_path = ROOT / param(p, "experiments_dir") / f"{experiment}.yaml"
    prompts_file, prompts_pin = generation_prompts(exp_path, experiment)
    prompts_path = ROOT / prompts_file
    prompts_sha = sha256_file(prompts_path)
    if prompts_sha != prompts_pin:
        raise ArtifactMismatchError(f"{prompts_path}: sha256 differs")
    prompts = {r.id: r.prompt for r in load_prompts(prompts_path)}
    entry = model_entry(ROOT / param(p, "models_file"), p["oracle"])
    if entry.chat_prefix is not None:
        raise ConfigError(f"{entry.key} is a chat model, not a base oracle")
    nfs = cfg.paths.cell_nfs
    cells = gen_cells(nfs.parents[1], param(p, "gen_stage"), experiment)
    gens: list[GenerationRecord] = []
    shas = {}
    for d in cells:
        recs, sha = read_cell_generations(d)
        gens += recs
        shas[str(d)] = sha
    ident = run_identity(cfg, entry, sha256_file(exp_path), prompts_sha, shas)
    if check_identity(nfs, ident):
        logger.info("cell {} already done; skip", cfg.cell_id)
        return
    device = param(p, "device")
    model, tokenizer = load_on_budget(entry, device)
    cuda = device.startswith("cuda")
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    t0 = time.monotonic()
    scored = score_oracle(
        model, tokenizer, entry, prompts, gens, int(param(p, "batch_size"))
    )
    records = []
    for s in scored:
        g = gens[s["gen_index"]]
        records.append(
            {
                "experiment": experiment,
                "regime": "real",
                "cell": {
                    "arm": g.arm,
                    "sampler": g.sampler,
                    "sample_index": g.sample_index,
                    "lam": g.lam,
                    "oracle": entry.key,
                },
                "trial": g.prompt_id,
                "content_class": g.content_class,
                "n_tokens": g.n_tokens,
                "n_oracle_tokens": s["n_oracle_tokens"],
                "nll": s["nll"],
                "ppl": s["ppl"],
                "underflow": s["underflow"],
            }
        )
    metrics = summarize(records, gens, scored, p)
    metrics.update(
        {
            "oracle": entry.key,
            "hub_id": entry.hub_id,
            "revision": entry.revision,
            "n_generations": len(gens),
            "n_empty": len(gens) - len(scored),
            "elapsed_s": round(time.monotonic() - t0, 1),
            "gpu": torch.cuda.get_device_name() if cuda else "cpu",
            "node": os.environ.get("LAB_NODE", socket.gethostname()),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "peak_mem_reserved_gib": torch.cuda.max_memory_reserved() / 2**30
            if cuda
            else None,
        }
    )
    outputs = write_records(nfs, records)
    metrics_path = nfs / "metrics.json"
    atomic_write_json(metrics_path, metrics)
    write_manifest(
        nfs,
        cfg,
        ident,
        [metrics_path, *outputs],
        inputs={
            "experiment_config": str(exp_path),
            "prompts_file": prompts_file,
            "prompts_sha256": prompts_sha,
            "model": entry.hub_id,
            "revision": entry.revision,
            "generations": shas,
        },
    )
    logger.info("cell {} done: {} texts scored", cfg.cell_id, len(records))


def summarize(
    records: Sequence[Mapping[str, Any]],
    gens: Sequence[GenerationRecord],
    scored: Sequence[Mapping[str, Any]],
    p: Mapping[str, Any],
) -> dict[str, Any]:
    """Per-arm summaries, ratios to the reference arm, tilt calibration.

    Raises:
        ConfigError: The reference arm has no scored text.
    """
    n_boot, seed = int(param(p, "n_boot")), int(param(p, "seed"))
    ref = param(p, "reference_arm")
    by_arm: dict[str, list[int]] = defaultdict(list)
    for i, r in enumerate(records):
        by_arm[r["cell"]["arm"]].append(i)
    if ref not in by_arm:
        raise ConfigError(f"no scored text of the reference arm {ref!r}")
    arms, ratios, lams = {}, {}, {}
    for arm, idx in sorted(by_arm.items()):
        rows = [records[i] for i in idx]
        texts = [gens[scored[i]["gen_index"]].text for i in idx]
        arms[arm] = arm_summary(
            rows, texts, param(p, "prose_classes"), n_boot, seed
        )
        if arm != ref:
            ratios[arm] = paired_ratio(
                rows, [records[i] for i in by_arm[ref]], n_boot, seed
            )
        if rows[0]["cell"]["sampler"] == "tilt":
            lams[arm] = rows[0]["cell"]["lam"]
    return {
        "reference_arm": ref,
        "arms": arms,
        "ratio_vs_unwatermarked": ratios,
        "tilt": tilt_summary(ratios, lams, param(p, "tilt_targets")),
    }
