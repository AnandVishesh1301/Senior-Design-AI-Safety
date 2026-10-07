"""PPW stage S1: record a replay bank of plain T=1 distributions + gates."""

from __future__ import annotations

import os
import random
import socket
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import transformers
from loguru import logger

from senior_design_ai_safety.config import CellConfig, ConfigError
from senior_design_ai_safety.ppw_hf_io import (
    BANK_FORMAT_VERSION,
    Bank,
    ModelEntry,
    PromptRecord,
    load_model,
    load_prompts,
    model_entry,
    open_bank,
    record_bank,
)
from senior_design_ai_safety.utils.run_io import (
    atomic_write_json,
    check_identity,
    sha256_file,
    write_manifest,
)

ROOT = Path(__file__).resolve().parents[1]
PARAMS = (
    "model_key",
    "models_file",
    "prompts_file",
    "prompts_sha256",
    "classes",
    "positions_per_prompt",
    "top_k_store",
    "top_ids_store",
    "max_new_tokens",
    "max_samples_per_prompt",
    "seed",
    "batch_size",
    "gates",
)
OPTIONAL_PARAMS = ("prompts_per_class",)
GATE_PARAMS = (
    "prose_classes",
    "prose_min_tokens",
    "prose_min_fraction",
    "max_mean_tail_mass",
    "openings_tokens",
    "step_buckets",
    "median_entropy_classes",
    "median_entropy_range",
)


def run_identity(cfg: CellConfig, entry: ModelEntry) -> dict[str, Any]:
    """Everything that changes this cell's bank or metrics."""
    p = cfg.params
    return {
        "bank_format": BANK_FORMAT_VERSION,
        "model": {
            k: v for k, v in asdict(entry).items() if k != "generic_user"
        },
        "temperature": p.get("temperature", 1.0),
        "device": p.get("device", "cuda"),
        **{k: p[k] for k in PARAMS if k not in ("models_file", "prompts_file")},
        **{k: p[k] for k in OPTIONAL_PARAMS if p.get(k) is not None},
    }


def select_prompts(
    path: Path,
    sha256: str,
    classes: Sequence[str],
    per_class: int | None = None,
) -> list[PromptRecord]:
    """Prompts of the requested classes, from a file with the expected hash.

    Args:
        path: Versioned prompt JSONL file.
        sha256: Expected file hash.
        classes: Classes to keep.
        per_class: Keep only the first `per_class` prompts of each class
            (file order); None keeps all.

    Raises:
        ConfigError: Hash mismatch, a class without prompts, or a bad
            `per_class`.
    """
    got = sha256_file(path)
    if got != sha256:
        raise ConfigError(f"{path}: sha256 {got} != configured {sha256}")
    if per_class is not None and (type(per_class) is not int or per_class < 1):
        raise ConfigError(f"per_class must be an int >= 1: {per_class!r}")
    prompts = load_prompts(path)
    empty = [c for c in classes if not any(r.cls == c for r in prompts)]
    if not classes or empty:
        raise ConfigError(f"{path}: no prompts for classes {empty or classes}")
    chosen = [r for r in prompts if r.cls in classes]
    if per_class is None:
        return chosen
    return [
        r
        for i, r in enumerate(chosen)
        if sum(q.cls == r.cls for q in chosen[:i]) < per_class
    ]


def _mean(x: np.ndarray) -> float | None:
    return float(x.mean()) if x.size else None


def bank_metrics(bank: Bank, gates: Mapping[str, Any]) -> dict[str, Any]:
    """Entropy, evidence and tail summaries plus the S2 gate inputs.

    Evidence per token is `H - 1 + sum p^2` (nats; the KL of the watermark
    alternative from the null, experiments notes E05d). Gate (ii) counts
    generated tokens without EOS and leaves out samples cut by the position
    quota before `prose_min_tokens`.
    """
    a, meta = bank.arrays, bank.meta
    classes = np.array([p["class"] for p in meta["prompts"]])
    cls = classes[np.asarray(a["prompt_index"])]
    ent = np.asarray(a["entropy"])
    evid = ent - 1.0 + np.asarray(a["sum_p2"])
    tail = np.asarray(a["tail_mass"])
    step = np.asarray(a["step"])
    prose = np.isin(cls, gates["prose_classes"])
    present = sorted(set(classes.tolist()))

    def summary(x: np.ndarray) -> dict[str, Any]:
        return {
            "overall": _mean(x),
            "prose": _mean(x[prose]),
            "by_class": {c: _mean(x[cls == c]) for c in present},
        }

    per_prompt = {
        p["id"]: {
            "positions": p["positions"],
            "samples_needed": sum(
                s["prompt_id"] == p["id"] for s in meta["samples"]
            ),
        }
        for p in meta["prompts"]
    }
    short = [
        pid
        for pid, v in per_prompt.items()
        if v["positions"] < meta["positions_per_prompt"]
    ]
    prose_ids = {
        p["id"] for p in meta["prompts"] if p["class"] in gates["prose_classes"]
    }
    min_tok = gates["prose_min_tokens"]
    eligible = [
        s["n_tokens"] - s["hit_eos"] >= min_tok
        for s in meta["samples"]
        if s["prompt_id"] in prose_ids
        and (s["hit_eos"] or s["n_tokens"] >= min_tok)
    ]
    frac = float(np.mean(eligible)) if eligible else None
    lo, hi = gates["median_entropy_range"]
    medians = {
        c: float(np.median(ent[cls == c]))
        for c in gates["median_entropy_classes"]
        if c in present
    }
    tail_mean = float(tail.mean())
    ev_summary = summary(evid)
    return {
        "n_positions": int(ent.size),
        "n_prompts": len(meta["prompts"]),
        "entropy_nats": {
            **summary(ent),
            "openings": _mean(ent[step < gates["openings_tokens"]]),
            "by_step": {
                f"{b0}-{b1 - 1}": _mean(ent[(step >= b0) & (step < b1)])
                for b0, b1 in gates["step_buckets"]
            },
            "median_by_class": {
                c: float(np.median(ent[cls == c])) for c in present
            },
        },
        "evidence_per_token": {
            "nats": ev_summary,
            "bits": _scale(ev_summary, 1.0 / np.log(2.0)),
        },
        "tail_mass": {
            "mean": tail_mean,
            "max": float(tail.max()),
            "p99": float(np.quantile(tail, 0.99)),
        },
        "per_prompt": per_prompt,
        "gates": {
            "i_positions_reached": {"pass": not short, "failing": short},
            "ii_prose_reach_min_tokens": {
                "pass": None
                if frac is None
                else frac >= gates["prose_min_fraction"],
                "fraction": frac,
                "n_samples": len(eligible),
            },
            "tail_mass_mean": {
                "pass": tail_mean <= gates["max_mean_tail_mass"],
                "value": tail_mean,
            },
            "iv_median_entropy_in_range": {
                c: {"median": m, "in_range": lo <= m <= hi}
                for c, m in medians.items()
            },
        },
    }


def _scale(x: Any, factor: float) -> Any:
    if isinstance(x, dict):
        return {k: _scale(v, factor) for k, v in x.items()}
    return None if x is None else x * factor


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def run(cfg: CellConfig) -> None:
    """Record one model's bank (heavy dir), then gate metrics and manifest."""
    if cfg.paths is None or cfg.paths.cell_local is None:
        raise ConfigError("ppw_bank needs a heavy dir (LAB_CELL_DIR_LOCAL)")
    p = cfg.params
    missing = [k for k in PARAMS if k not in p]
    missing += [
        f"gates.{k}" for k in GATE_PARAMS if k not in p.get("gates", {})
    ]
    if missing:
        raise ConfigError(f"ppw_bank params missing {missing}")
    entry = model_entry(ROOT / p["models_file"], p["model_key"])
    prompts_path = ROOT / p["prompts_file"]
    prompts = select_prompts(
        prompts_path,
        p["prompts_sha256"],
        p["classes"],
        p.get("prompts_per_class"),
    )
    ident = run_identity(cfg, entry)
    nfs = cfg.paths.cell_nfs
    if check_identity(nfs, ident):
        logger.info("cell {} already done; skip", cfg.cell_id)
        return
    _seed_everything(p["seed"])
    device = p.get("device", "cuda")
    cuda = device.startswith("cuda")
    if cuda and not torch.cuda.is_available():
        raise RuntimeError(f"device {device} requested but CUDA is unavailable")
    model, tokenizer = load_model(entry, device)
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    t0 = time.monotonic()
    bank_dir = cfg.paths.cell_local / "bank"
    files = record_bank(
        model,
        tokenizer,
        entry,
        prompts,
        bank_dir,
        positions_per_prompt=p["positions_per_prompt"],
        top_k_store=p["top_k_store"],
        top_ids_store=p["top_ids_store"],
        max_new_tokens=p["max_new_tokens"],
        max_samples_per_prompt=p["max_samples_per_prompt"],
        seed=p["seed"],
        batch_size=p["batch_size"],
        temperature=p.get("temperature", 1.0),
    )
    metrics = {
        **bank_metrics(open_bank(bank_dir), p["gates"]),
        "model_key": entry.key,
        "hub_id": entry.hub_id,
        "revision": entry.revision,
        "dtype": entry.dtype,
        "gpu": torch.cuda.get_device_name() if cuda else "cpu",
        "node": os.environ.get("LAB_NODE", socket.gethostname()),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "elapsed_s": round(time.monotonic() - t0, 1),
        "peak_mem_reserved_gib": (
            torch.cuda.max_memory_reserved() / 2**30 if cuda else None
        ),
        "bank_dir": str(bank_dir),
    }
    metrics_path = nfs / "metrics.json"
    atomic_write_json(metrics_path, metrics)
    write_manifest(
        nfs,
        cfg,
        ident,
        [metrics_path, *files],
        inputs={
            "model": entry.hub_id,
            "revision": entry.revision,
            "prompts_file": p["prompts_file"],
            "prompts_sha256": p["prompts_sha256"],
        },
    )
    logger.info(
        "cell {} done: {} positions, gates {}",
        cfg.cell_id,
        metrics["n_positions"],
        metrics["gates"],
    )
