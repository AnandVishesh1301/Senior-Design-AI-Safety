"""PPW S10 cost: sampler overhead (GPU) and verification cost (CPU), E17.

A cell is one GPU class (`gpu_class`, recorded and checked against the
device name). Parts (`parts`):

- `sampler`: the manual HF loop (`ppw_hf_io.decode_batch`) on the E17
  model (Qwen2.5-0.5B fp32) with the plain chooser and the PPW chooser
  (`ppw_gen_io.PPWChooser`, C3x16, bench key set and records), each
  wrapped in `ppw_gen_io.TimedChooser` (CUDA-synchronized). Per batch
  size, warmup then `repeats` sessions alternating plain/PPW (ABBA);
  every session generates `lengths[0]` tokens per row without EOS.
  Sampler time = time in the chooser; model time = the rest of the loop
  (forward, softmax). Reported: medians/p95 with bootstrap CIs
  (`benchstats.summarize_timings`), PPW sampler/model time (the draft's
  "11% of model time", T52) and the matched throughput overhead vs plain
  (`benchstats.matched_overhead`). Other compute processes on the GPU
  mark the cell `contended` (no absolute claim then; critic B6).
- `verify`: single-thread NumPy (`threadpool_limits(1)`, CPU model
  recorded) on watermarked replay messages from the prep bank
  (`ppw_throughput.replay_messages`; p_hat = the recorded distribution,
  so the scorer pass is excluded): per message `verify_artifact` wall and
  stage times, and the private chunk-table time per P slot (2^w
  hypotheses; match with top-64 + observed candidates, T53).

Workspace notes `20261006_ppw_experiments.md` §9 E17, A33, A34.
"""

from __future__ import annotations

import os
import socket
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
import transformers
from loguru import logger
from threadpoolctl import threadpool_limits

from pipelines.ppw_quality import load_on_budget
from pipelines.ppw_replay import resolve_bank, verify_bank
from pipelines.ppw_throughput import (
    _cpu_model,
    _gpu_snapshot,
    ppw_states,
    replay_bank,
    replay_messages,
    time_verify,
)
from senior_design_ai_safety.config import CellConfig, ConfigError
from senior_design_ai_safety.ppw import experiments as X
from senior_design_ai_safety.ppw.benchstats import (
    matched_overhead,
    summarize_timings,
    tokens_per_s,
)
from senior_design_ai_safety.ppw.codeword import build_synthetic_index
from senior_design_ai_safety.ppw.decode import (
    extract_evidence,
    org_verifier,
    private_tables,
    verify_artifact,
)
from senior_design_ai_safety.ppw.decode_private import Statistic, decode_index
from senior_design_ai_safety.ppw.keys import (
    ROLE_ORG,
    OrgMode,
    Role,
    keyset_keyring,
    keyset_org_root,
)
from senior_design_ai_safety.ppw.params import PPWParams
from senior_design_ai_safety.ppw_experiments_io import load_experiment
from senior_design_ai_safety.ppw_gen_io import PPWChooser, TimedChooser
from senior_design_ai_safety.ppw_hf_io import (
    decode_batch,
    load_prompts,
    model_entry,
    multinomial_chooser,
    render_prompt_ids,
)
from senior_design_ai_safety.utils.run_io import (
    atomic_write_json,
    check_identity,
    sha256_file,
    write_manifest,
)

ROOT = Path(__file__).resolve().parents[1]
GPU_CLASSES = {"A100": "A100", "Ada": "RTX 6000 Ada"}
PARTS = ("sampler", "verify")
PARAMS = ("gpu_class", "experiment", "parts")
DEFAULTS: Mapping[str, Any] = {
    "experiments_dir": "configs/ppw/experiments",
    "models_file": "configs/ppw/models.yaml",
    "prompts_file": "configs/ppw/prompts/ppw_prompts_v1.jsonl",
    "prompts_sha256": None,
    "bank_run_set": None,
    "bank_stage": "bank",
    "bank_cell": "all",
    "n_boot": 2000,
    "device": "cuda",
}
NO_EOS: tuple[int, ...] = ()
ARMS = ("plain", "ppw")


def param(p: Mapping[str, Any], key: str) -> Any:
    """Return a cell param or its default."""
    return p.get(key, DEFAULTS.get(key))


def abba(repeats: int) -> list[tuple[str, str]]:
    """Session order: (plain, ppw) on even repeats, (ppw, plain) on odd."""
    return [ARMS if r % 2 == 0 else ARMS[::-1] for r in range(repeats)]


def session_times(total_s: float, chooser_s: float) -> dict[str, float]:
    """Split one session's wall time into sampler and model time.

    Raises:
        ValueError: Chooser time not inside (0, total).
    """
    if not 0.0 <= chooser_s < total_s:
        raise ValueError(f"chooser {chooser_s} s outside [0, {total_s}) s")
    model = total_s - chooser_s
    return {
        "total_s": total_s,
        "sampler_s": chooser_s,
        "model_s": model,
        "sampler_over_model": chooser_s / model,
    }


def _summary(values: Sequence[float], n_boot: int) -> dict[str, Any]:
    s = summarize_timings(values, n_boot=n_boot)
    return {
        "value": s.median.value,
        "lo": s.median.lo,
        "hi": s.median.hi,
        "p95": s.p95.value,
        "mean": s.mean,
        "n": s.n,
    }


def sampler_metrics(
    sessions: Sequence[Mapping[str, Any]],
    batch: int,
    new_tokens: int,
    n_boot: int,
) -> dict[str, Any]:
    """Summaries of one batch size's timed sessions (plain and PPW).

    Args:
        sessions: Timed sessions (`arm`, `repeat`, `session_times` keys).
        batch: Rows per session.
        new_tokens: Tokens per row.
        n_boot: Bootstrap replicates.

    Returns:
        Per arm medians (total, sampler, model, sampler/model), and the
        matched PPW-vs-plain throughput overhead; `sampler_over_model`
        is the PPW chooser's share (T52).
    """
    by = {
        a: sorted((s for s in sessions if s["arm"] == a), key=_rep)
        for a in ARMS
    }
    out: dict[str, Any] = {}
    for arm, rows in by.items():
        out[arm] = {
            k: _summary([r[k] for r in rows], n_boot)
            for k in ("total_s", "sampler_s", "model_s", "sampler_over_model")
        }
    out["sampler_over_model"] = out["ppw"]["sampler_over_model"]
    tput = {
        a: tokens_per_s([r["total_s"] for r in rows], batch, new_tokens)
        for a, rows in by.items()
    }
    if len(by["plain"]) >= 2 and len(by["plain"]) == len(by["ppw"]):
        ov = matched_overhead(tput["ppw"], tput["plain"], n_boot=n_boot)
        out["overhead_pct"] = {
            "value": ov.overhead_pct.value,
            "lo": ov.overhead_pct.lo,
            "hi": ov.overhead_pct.hi,
            "n_pairs": ov.n_pairs,
        }
    return out


def _rep(s: Mapping[str, Any]) -> int:
    return int(s["repeat"])


def _sync(model: Any) -> None:
    if model.device.type == "cuda":
        torch.cuda.synchronize(model.device)


def bench_sampler(
    model: Any,
    entry: Any,
    prompt_ids: Sequence[Sequence[int]],
    opts: Mapping[str, Any],
    new_tokens: int,
    seed: int,
) -> list[dict[str, Any]]:
    """Run warmup and timed sessions for every batch size.

    Returns:
        One row per session: batch, arm, repeat, warmup flag and times.
    """
    rows = []
    warm, reps = int(opts["warmup"]), int(opts["repeats"])
    for b in opts["batches"]:
        prompts = [prompt_ids[i % len(prompt_ids)] for i in range(b)]
        for r, order in enumerate(abba(warm + reps)):
            for arm in order:
                inner = multinomial_chooser
                if arm == "ppw":
                    states = ppw_states(
                        seed,
                        int(opts["key_idx"]),
                        Role.RECIPIENT.value,
                        int(opts["n_records"]),
                        b,
                        r,
                    )
                    inner = PPWChooser(states)
                chooser = TimedChooser(inner)
                _sync(model)
                t0 = time.perf_counter()
                out = decode_batch(
                    model,
                    prompts,
                    new_tokens,
                    chooser,
                    [seed + i for i in range(b)],
                    NO_EOS,
                    real_vocab_size=entry.real_vocab_size,
                    temperature=1.0,
                )
                _sync(model)
                total = time.perf_counter() - t0
                if {len(x) for x in out.ids} != {new_tokens}:
                    raise RuntimeError(f"B={b}: rows stopped early")
                rows.append(
                    {
                        "batch": b,
                        "arm": arm,
                        "repeat": r - warm,
                        "warmup": r < warm,
                        **session_times(total, chooser.seconds),
                    }
                )
        logger.info("sampler bench B={} done", b)
    return rows


def bench_verify(
    bank: Any,
    p: PPWParams,
    exp: X.ExperimentConfig,
    opts: Mapping[str, Any],
    stats: Sequence[str],
) -> dict[str, Any]:
    """Single-thread verification cost on watermarked replay messages.

    Returns:
        Per statistic and length: message wall ms, stage ms, P slots, and
        private table ms per P slot.
    """
    master = X.master_secret(exp.seed)
    keys = keyset_keyring(master, 0, Role.RECIPIENT)
    org = org_verifier(
        OrgMode.SHARED,
        keyset_org_root(master, 0, ROLE_ORG[Role.RECIPIENT]),
        list(range(p.epochs_searched)),
    )
    dix = decode_index(build_synthetic_index(keys, p, exp.N)[0], p)
    n_warm, n_msg = int(opts["warmup"]), int(opts["messages"])

    def verify(messages: list, stat: Statistic, scoring: list | None) -> Any:
        return verify_artifact(
            messages, keys, p, stat, scoring=scoring, index=dix, org=org
        )

    out: dict[str, Any] = {}
    for length in opts["lengths"]:
        rng = X.trial_rng("cost", exp.experiment, {"n": length}, 0)
        msgs = replay_messages(
            bank, keys, p, length, "watermarked", n_warm + n_msg, exp.N, rng
        )
        for stat_name in stats:
            stat = Statistic(stat_name)
            res = time_verify(msgs, stat, n_warm, verify)
            per_slot = []
            for m in msgs[n_warm:]:
                scoring = None if stat is Statistic.TEXT else m["scoring"]
                ev = extract_evidence(m["tokens"], keys, p, scoring)
                n_p = int((ev.layer == "P").sum())
                t0 = time.perf_counter()
                private_tables(ev, keys, p, stat)
                if n_p:
                    per_slot.append(1e3 * (time.perf_counter() - t0) / n_p)
            out[f"{stat_name}/L{length}"] = {
                **res,
                "table_ms_per_slot": per_slot,
            }
            logger.info(
                "{} L={}: {:.1f} ms/msg, {:.2f} ms per P slot",
                stat_name,
                length,
                float(np.median(res["msg_ms"])),
                float(np.median(per_slot)) if per_slot else float("nan"),
            )
    return out


def verify_metrics(
    raw: Mapping[str, Any], stats: Sequence[str], n_boot: int
) -> dict[str, Any]:
    """Per-statistic per-slot table cost (pooled lengths) and msg times."""
    per_slot, msg = {}, {}
    for stat in stats:
        vals = [
            v
            for key, r in raw.items()
            if key.split("/")[0] == stat
            for v in r["table_ms_per_slot"]
        ]
        if vals:
            per_slot[stat] = _summary(vals, n_boot)
        for key, r in raw.items():
            if key.split("/")[0] == stat:
                msg[key] = _summary(r["msg_ms"], n_boot)
    return {"per_slot_ms": per_slot, "msg_ms": msg}


def _validate(p: Mapping[str, Any]) -> None:
    missing = [k for k in PARAMS if k not in p]
    if missing:
        raise ConfigError(f"ppw_cost params missing {missing}")
    if p["gpu_class"] not in GPU_CLASSES:
        raise ConfigError(f"gpu_class must be one of {sorted(GPU_CLASSES)}")
    parts = list(p["parts"])
    if not parts or not set(parts) <= set(PARTS):
        raise ConfigError(f"parts must be a non-empty subset of {PARTS}")
    if "verify" in parts and not param(p, "bank_run_set"):
        raise ConfigError("the verify part needs bank_run_set")


def run(cfg: CellConfig) -> None:
    """Run the cost benches of one GPU class; metrics; manifest last.

    Cell params: `gpu_class` (A100 | Ada), `experiment` (E17), `parts`
    (sampler, verify) plus `DEFAULTS` overrides.

    Raises:
        ConfigError: Bad params, a device of another class, a missing
            bank or prompts mismatch.
        GpuContendedError: The model does not fit on the GPU.
    """
    if cfg.paths is None:
        raise ConfigError("ppw_cost needs cell paths")
    p = cfg.params
    _validate(p)
    exp_dir = ROOT / param(p, "experiments_dir")
    exp, exp_sha = load_experiment(exp_dir / f"{p['experiment']}.yaml")
    arm = exp.arms[0]
    params = X.params_for(arm, arm.codewords[0], arm.hs[0])
    opts = exp.options
    nfs = cfg.paths.cell_nfs
    inputs: dict[str, Any] = {"experiment_sha256": exp_sha}
    bank_src = None
    if "verify" in p["parts"]:
        bank_src = resolve_bank(
            nfs.parents[3],
            param(p, "bank_run_set"),
            param(p, "bank_stage"),
            param(p, "bank_cell"),
            arm.models[0],
        )
        inputs["bank"] = {"cell": bank_src.cell, **bank_src.sha256}
    prompts_path = ROOT / param(p, "prompts_file")
    prompts_sha = sha256_file(prompts_path)
    want = param(p, "prompts_sha256")
    if want is not None and want != prompts_sha:
        raise ConfigError(f"{prompts_path}: sha256 differs from the pin")
    inputs["prompts_sha256"] = prompts_sha
    ident = {
        "stage": "cost",
        "experiment": X.to_dict(exp),
        **inputs,
        **{k: param(p, k) for k in (*PARAMS, *DEFAULTS)},
    }
    if check_identity(nfs, ident):
        logger.info("cell {} already done; skip", cfg.cell_id)
        return
    n_boot = int(param(p, "n_boot"))
    metrics: dict[str, Any] = {
        "gpu_class": p["gpu_class"],
        "node": os.environ.get("LAB_NODE", socket.gethostname()),
        "cpu_model": _cpu_model(),
        "codeword": arm.codewords[0],
    }
    if "sampler" in p["parts"]:
        metrics.update(
            _sampler_part(exp, arm, opts["sampler"], prompts_path, p, n_boot)
        )
    if "verify" in p["parts"]:
        verify_bank(bank_src)
        bank = replay_bank(
            Path(bank_src.meta_path).parent, opts["verify"]["bank_classes"]
        )
        stats = list(arm.verifiers)
        with threadpool_limits(limits=int(opts["verify"]["threads"])):
            raw = bench_verify(bank, params, exp, opts["verify"], stats)
        metrics["verify"] = verify_metrics(raw, stats, n_boot)
        metrics["verify_raw"] = raw
    metrics_path = nfs / "metrics.json"
    atomic_write_json(metrics_path, metrics)
    write_manifest(nfs, cfg, ident, [metrics_path], inputs=inputs)
    logger.info("cell {} done", cfg.cell_id)


def _sampler_part(
    exp: X.ExperimentConfig,
    arm: X.Arm,
    opts: Mapping[str, Any],
    prompts_path: Path,
    p: Mapping[str, Any],
    n_boot: int,
) -> dict[str, Any]:
    entry = model_entry(ROOT / param(p, "models_file"), arm.models[0])
    device = param(p, "device")
    if not device.startswith("cuda") or not torch.cuda.is_available():
        raise ConfigError("the sampler part needs a CUDA device")
    name = torch.cuda.get_device_name(device)
    if GPU_CLASSES[p["gpu_class"]] not in name:
        raise ConfigError(f"device {name!r} is not a {p['gpu_class']}")
    model, tokenizer = load_on_budget(entry, device)
    classes = set(opts["prompt_classes"])
    prompt_ids = [
        render_prompt_ids(tokenizer, entry, r.prompt)
        for r in load_prompts(prompts_path)
        if r.cls in classes
    ]
    before = _gpu_snapshot()
    rows = bench_sampler(
        model, entry, prompt_ids, opts, arm.lengths[0], int(exp.seed)
    )
    after = _gpu_snapshot()
    contended = any(g["other_procs"] for g in (*before, *after))
    timed = [r for r in rows if not r["warmup"]]
    return {
        "device": name,
        "contended": contended,
        "gpu_before": before,
        "gpu_after": after,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "sampler": {
            f"b{b}": sampler_metrics(
                [r for r in timed if r["batch"] == b],
                b,
                arm.lengths[0],
                n_boot,
            )
            for b in opts["batches"]
        },
        "sampler_sessions": rows,
    }
