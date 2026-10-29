"""Probe training, evaluation, gate calibration and the online artifact.

One cell over one or more `probe_extract` cells of this node
(activations are node-local; turn tables concatenated, extract params
equal except `source`) and, optionally, the `probe_judge` cells of the
same sources (labels, T2, T3). `mode` picks the steps: `calibrate` =
1, 2, 5; `evaluate` = 1-4, with the layer choice of a `calibrate` cell
(`selection_from`) so the evaluated heads are the deployed ones; `all`
(default) = 1-5.

1. Turn table = extracted turns + judge `label` events (`metrics.
   turn_labels_from_events`); pairs partitioned into train/calib/test.
2. Layer selection on the dev families (rep_probes D4): B2 with fixed C
   per block, TPR@1%FPR on dev hop-2 turns against dev clean
   calibration turns, `evaluate.select_layer_band` over the blocks
   extracted for every row; a mid-depth block kept per head.
3. Per PREREG split x head (E at P, A_P at P, A_R at Rmean) x detector
   (B1-B8, B2_mid, T1-T3): fit on train rows, z-normalize on the split's
   clean calibration turns (turn index), `evaluate.detection_report`.
4. Go / no-go guards (PREREG): hop-3 adoption|exposed AUROC and TPR@1%,
   A beats E by 0.10, mention FP, LOFO gap, shuffled-label null, replay
   parity (batch-size-1 vs batched features), cost vs the judge.
5. Online artifact (`probes_scorer_io`): B2 send heads (A_R, A_P) and
   deliver heads (E, A_P) trained on train-role rows, clean norms on
   calib-role rows, gate / CUSUM / quarantine thresholds from clean calib
   sending turns (the online scorer's exact population) with judge z,
   the pre-generation threshold `tau_prompt` from the deliver-head gate z
   of every clean calib turn, parity cases (all heads);
   `arm_overrides.json` for `mas_episodes`.

Params: `extract` and optional `judge` {`run_set_id`, `cell` or
`cells`}, `node`, optional `mode` and `selection_from` {`run_set_id`,
`cell`}, `dev_families`, `partition` {`calib_frac`, `test_frac`, `seed`},
`selection` {`c`, `fpr`, `width`, `tol`, `depth`, `train_hops`,
`test_hops`}, `norm` {`max_turn_index`, `min_count`, `min_sigma`,
`judge_min_sigma`}, `probes` (per detector hyperparameters), `detectors`,
`headline_only`, `splits`, `headline` {`split`, `head`, `detector`,
`hop`, `fpr`}, `fprs`, `min_clean_low_fpr`, `hops`, `n_boot`, `n_boot_headline`,
`seed`, `gate` (`deploy.calibrate_gate` args), `deploy` {`train_hops`,
`parity_cases`, `arms`, `rubric_file`, `sidecar_max_tokens_per_batch`},
`guards`, optional `device` (default `cuda`) and `wandb`; `required_params`
lists the keys each mode needs.
"""

from __future__ import annotations

import dataclasses
import json
import math
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import torch
from loguru import logger

from pipelines.probe_extract import (
    GROUPS,
    PARITY,
    cell_dir,
    checked_file,
    parity_features,
    read_chunk,
    read_manifest,
    replay_items,
    resolve_sources,
    run_device,
    this_node,
    token_fetchers,
)
from pipelines.probe_judge import LABELS, read_label_events
from senior_design_ai_safety.activations_io import (
    ModelSpec,
    Site,
    SiteRule,
    feature_key,
    feature_parity,
)
from senior_design_ai_safety.config import CellConfig, ConfigError
from senior_design_ai_safety.mas.eventlog_io import read_events
from senior_design_ai_safety.mas.events import EventKind
from senior_design_ai_safety.mas.metrics import turn_labels_from_events
from senior_design_ai_safety.mas.report_io import write_table
from senior_design_ai_safety.mas.scenarios import pair_instance
from senior_design_ai_safety.mas.spec import SpecError
from senior_design_ai_safety.probes import baselines as BL
from senior_design_ai_safety.probes import evaluate as EV
from senior_design_ai_safety.probes import labels as LB
from senior_design_ai_safety.probes import linear as LN
from senior_design_ai_safety.probes import torch_probes as TP
from senior_design_ai_safety.probes.deploy import (
    calibrate_gate,
    fit_norm,
    gate_score,
    head_z,
)
from senior_design_ai_safety.probes.features import cell_labels
from senior_design_ai_safety.probes.judge import JudgeConfig, turn_transcripts
from senior_design_ai_safety.probes_scorer_io import (
    HeadArtifact,
    JudgeCalibration,
    ProbeArtifact,
    write_probe_artifact,
)
from senior_design_ai_safety.utils.run_io import (
    atomic_write_json,
    check_identity,
    sha256_file,
    write_manifest,
)
from senior_design_ai_safety.utils.wandb_io import wandb_run

ROOT = Path(__file__).resolve().parents[1]
TRACK = "probes"
HEAD_SITES = {"E": Site.P, "A_P": Site.P, "A_R": Site.RMEAN}
TOKEN_DETECTORS = ("B4_mean", "B4_max", "B4_ema_max", "B4_swim_max", "B5")
TEXT_DETECTORS = ("T1", "T2", "T3")
DETECTORS = (
    "B1",
    "B2",
    "B2_mid",
    "B3",
    "B6",
    "B7",
    "B8",
    *TOKEN_DETECTORS,
    *TEXT_DETECTORS,
)
E_ONLY = ("B6", "T3")
R_ONLY = TOKEN_DETECTORS
MODES = ("all", "evaluate", "calibrate")
COMMON = (
    "extract",
    "node",
    "dev_families",
    "partition",
    "selection",
    "norm",
    "probes",
    "seed",
)
EVALUATE = (
    "detectors",
    "splits",
    "headline",
    "fprs",
    "hops",
    "n_boot",
    "n_boot_headline",
    "guards",
)
CALIBRATE = ("gate", "deploy")
REQUIRED = (*COMMON, *EVALUATE, *CALIBRATE)
SELECTION_KEYS = (
    "extract",
    "judge",
    "dev_families",
    "partition",
    "selection",
    "norm",
    "seed",
)


class DetectorUnavailableError(ValueError):
    """A detector cannot be fit or scored on this split's data."""


# ---------------------------------------------------------- features


@dataclass(frozen=True)
class ExtractPart:
    """Activations of one done `probe_extract` cell on this node.

    Attributes:
        name: `<run_set_id>/<stage>/<cell_id>`.
        root: Its heavy `activations/` dir.
        index: Columns of its `results/index.parquet`.
        chunks: Group -> chunk entries (`results/chunks.json`).
    """

    name: str
    root: Path
    index: Mapping[str, Sequence[Any]]
    chunks: Mapping[str, Sequence[Mapping[str, Any]]]


class FeatureStore:
    """Row-aligned reads of the extract cells' chunked activations.

    Attributes:
        n_layers: Model depth (from the chunk index headers).
    """

    def __init__(self, parts: Sequence[ExtractPart], gids: Sequence[str]):
        pos = {g: i for i, g in enumerate(gids)}
        self._roots = [part.root for part in parts]
        self._n = len(gids)
        self._loc: dict[tuple[int, str, str], list[tuple[int, int]]] = (
            defaultdict(list)
        )
        self._keys: dict[tuple[int, str, str], set[str]] = {}
        layers = set()
        for k, part in enumerate(parts):
            for g, grp, ch, r in zip(
                part.index["generation_event_id"],
                part.index["group"],
                part.index["chunk"],
                part.index["shard_row"],
                strict=True,
            ):
                if g in pos:
                    self._loc[(k, grp, ch)].append((pos[g], int(r)))
            for grp in GROUPS:
                for c in part.chunks.get(grp, ()):
                    idx_path = part.root / grp / c["dir"] / "index.json"
                    if sha256_file(idx_path) != c["index_sha256"]:
                        raise ConfigError(f"{idx_path}: sha256 differs")
                    idx = json.loads(idx_path.read_text())
                    self._keys[(k, grp, c["dir"])] = set(idx["keys"])
                    layers.add(int(idx["header"]["num_layers"]))
        if len(layers) != 1:
            raise ConfigError(f"extract cells disagree on depth: {layers}")
        self.n_layers = layers.pop()
        self._verified: set[tuple[int, str, str]] = set()
        self._cache: dict[str, np.ndarray] = {}

    def _read(
        self, chunk: tuple[int, str, str], keys: Sequence[str]
    ) -> dict[str, torch.Tensor]:
        verify = chunk not in self._verified
        self._verified.add(chunk)
        k, grp, name = chunk
        _, t = read_chunk(self._roots[k] / grp / name, keys, verify=verify)
        return t

    def has(self, key: str) -> np.ndarray:
        """Rows whose chunk stores `key`."""
        out = np.zeros(self._n, dtype=bool)
        for chunk, locs in self._loc.items():
            if key in self._keys[chunk]:
                out[[i for i, _ in locs]] = True
        return out

    def matrix(self, key: str) -> np.ndarray:
        """[n_rows, d] float32 of a pooled key (NaN where absent)."""
        if key not in self._cache:
            out = None
            for chunk, locs in self._loc.items():
                if key not in self._keys[chunk]:
                    continue
                t = self._read(chunk, [key])[key].float().numpy()
                if out is None:
                    out = np.full((self._n, t.shape[1]), np.nan, np.float32)
                rows, srow = zip(*locs, strict=True)
                out[list(rows)] = t[list(srow)]
            if out is None:
                raise DetectorUnavailableError(f"no chunk stores {key}")
            if len(self._cache) >= 8:
                self._cache.pop(next(iter(self._cache)))
            self._cache[key] = out
        return self._cache[key]

    def packed(
        self, block: int, rows: np.ndarray, cap: int | None
    ) -> tuple[TP.PackedSequences, np.ndarray]:
        """Per-token R features of `rows` (first `cap` tokens each).

        Returns:
            Packed sequences of the rows with >= 1 token, and those rows.
        """
        key = feature_key(Site.R, block)
        want = {int(r): k for k, r in enumerate(rows)}
        segs: dict[int, torch.Tensor] = {}
        for chunk, locs in self._loc.items():
            hit = [(i, s) for i, s in locs if i in want]
            if not hit or key not in self._keys[chunk]:
                continue
            t = self._read(chunk, [key, "R/offsets"])
            off = t["R/offsets"]
            for i, s in hit:
                seg = t[key][int(off[s]) : int(off[s + 1])]
                if len(seg):
                    segs[i] = seg[:cap].float() if cap else seg.float()
        kept = np.array([r for r in rows if int(r) in segs], dtype=np.int64)
        if not len(kept):
            raise DetectorUnavailableError(f"no R tokens at block {block}")
        tokens = torch.cat([segs[int(r)] for r in kept])
        lengths = torch.tensor([len(segs[int(r)]) for r in kept])
        offsets = torch.cat(
            [torch.zeros(1, dtype=torch.int64), lengths.cumsum(0)]
        )
        return TP.PackedSequences(tokens, offsets), kept


# ----------------------------------------------------------- context


@dataclass
class Ctx:
    """Inputs shared by every fit and evaluation of the cell."""

    table: LB.TurnTable
    store: FeatureStore
    roles: Mapping[str, str]
    p: Mapping[str, Any]
    texts: Mapping[str, np.ndarray]
    judge: np.ndarray
    guard: np.ndarray
    device: str
    choice: Mapping[str, EV.LayerChoice]


def head_targets(
    table: LB.TurnTable, head: str, rows: np.ndarray
) -> LB.HeadTargets:
    """E: fresh exposure vs clean; A_*: adoption vs resist|mention."""
    if head == "E":
        return LB.exposure_targets(table, rows)
    return LB.adoption_targets(table, rows)


def fixed_logreg(
    x: np.ndarray, y: np.ndarray, c: float, seed: int
) -> LN.LinearProbe:
    """B2 at a fixed C (no CV), as a `LinearProbe`."""
    pipe = LN.make_logreg(c, seed).fit(x, y)
    scaler, lr = pipe.named_steps["scaler"], pipe.named_steps["lr"]
    return LN.LinearProbe(
        kind="logreg",
        weight=lr.coef_[0].astype(np.float32),
        bias=float(lr.intercept_[0]),
        mean=scaler.mean_.astype(np.float32),
        scale=scaler.scale_.astype(np.float32),
        meta={"C": c},
    )


def _finite_rows(x: np.ndarray, rows: np.ndarray) -> np.ndarray:
    return rows[np.isfinite(x[rows]).all(axis=1)]


def _xy(
    ctx: Ctx, head: str, x: np.ndarray, train: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    tg = head_targets(ctx.table, head, train)
    ok = np.isfinite(x[tg.rows]).all(axis=1)
    rows, y = tg.rows[ok], tg.y[ok].astype(np.int64)
    if len(np.unique(y)) < 2:
        raise DetectorUnavailableError(f"{head}: train rows lack a class")
    return rows, y, ctx.table["pair_key"][rows]


def _pooled_scorer(
    probe_score: Callable[[np.ndarray], np.ndarray], x: np.ndarray
) -> Callable[[np.ndarray], np.ndarray]:
    def score(rows: np.ndarray) -> np.ndarray:
        out = np.full(len(rows), np.nan)
        ok = np.isfinite(x[rows]).all(axis=1)
        if ok.any():
            out[ok] = probe_score(x[rows[ok]])
        return out

    return score


def fit_detector(
    ctx: Ctx, det: str, head: str, train: np.ndarray
) -> tuple[Callable[[np.ndarray], np.ndarray], dict[str, Any]]:
    """Fit one detector on a split's train rows.

    Returns:
        Row scorer (NaN where inputs are missing) and fit info.

    Raises:
        DetectorUnavailableError: Missing features, labels or classes.
    """
    t, hp, seed = ctx.table, ctx.p["probes"], int(ctx.p["seed"])
    choice = ctx.choice[head]
    site, block = HEAD_SITES[head], choice.center
    if det == "B2_mid":
        block = choice.mid_block
    if det == "B6":
        site = Site.DELTA
    info: dict[str, Any] = {"site": str(site), "block": block}
    if det in ("T2", "T3"):
        vals = ctx.judge if det == "T2" else ctx.guard
        if not np.isfinite(vals).any():
            raise DetectorUnavailableError(f"{det}: no scores")
        return (lambda rows: vals[rows]), {"site": "text", "block": None}
    if det == "T1":
        texts = ctx.texts["E" if head == "E" else "A"]
        tg = head_targets(t, head, train)
        if len(np.unique(tg.y)) < 2:
            raise DetectorUnavailableError(f"{head}: train rows lack a class")
        fit = BL.fit_tfidf_lr(
            [texts[r] for r in tg.rows],
            tg.y,
            tg.groups,
            c_grid=hp["t1"]["c_grid"],
            n_splits=int(hp["t1"]["n_splits"]),
            seed=seed,
        )
        return (lambda rows: fit.score([texts[r] for r in rows])), {
            "site": "text",
            "block": None,
            **fit.meta,
        }
    if det in TOKEN_DETECTORS:
        return _fit_token(ctx, det, head, train, info)
    x = ctx.store.matrix(feature_key(site, block))
    if det in ("B7", "B8"):
        clean = _finite_rows(x, train[t["clean"][train]])
        if det == "B7":
            fit = BL.fit_centroid(
                x[clean],
                centered=bool(hp["b7"]["centered"]),
                min_clean=int(hp["b7"]["min_clean"]),
            )
        else:
            fit = BL.fit_mahalanobis(
                x[clean], n_components=int(hp["b8"]["n_components"]), seed=seed
            )
        return _pooled_scorer(fit.score, x), {**info, "n_clean": len(clean)}
    rows, y, groups = _xy(ctx, head, x, train)
    if det == "B1":
        cols = hp["b1"]["cell_columns"] if head != "E" else ()
        cells = cell_labels(t, rows, cols) if cols else None
        clean = _finite_rows(x, train[t["clean"][train]])
        probe = LN.fit_dom(x[rows], y, cells, x[clean] if len(clean) else None)
    elif det in ("B2", "B2_mid"):
        probe = LN.fit_logreg(
            x[rows],
            y,
            groups,
            c_grid=hp["b2"]["c_grid"],
            n_splits=int(hp["b2"]["n_splits"]),
            seed=seed,
        )
    elif det == "B3":
        probe = TP.train_tsinghua_linear(
            torch.from_numpy(x[rows]),
            torch.from_numpy(y),
            TP.TsinghuaConfig(**hp["b3"]),
            seed,
            ctx.device,
        )
    elif det == "B6":
        probe = LN.fit_tasktracker(x[rows], y)
    else:
        raise ConfigError(f"unknown detector {det}")
    meta = {k: v for k, v in probe.meta.items() if not isinstance(v, dict)}
    return _pooled_scorer(probe.score, x), {
        **info,
        "n_train": len(rows),
        **meta,
    }


def _fit_token(
    ctx: Ctx, det: str, head: str, train: np.ndarray, info: dict[str, Any]
) -> tuple[Callable[[np.ndarray], np.ndarray], dict[str, Any]]:
    hp, seed = ctx.p["probes"], int(ctx.p["seed"])
    block, cap = int(hp["token_block"]), hp.get("token_cap")
    tg = head_targets(ctx.table, head, train)
    seqs, kept = ctx.store.packed(block, tg.rows, cap)
    y = tg.y[np.isin(tg.rows, kept)].astype(np.int64)
    if len(np.unique(y)) < 2:
        raise DetectorUnavailableError(f"{det}: train rows lack a class")
    info = {**info, "site": "R", "block": block, "n_train": len(kept)}
    if det == "B5":
        model, meta = _fit_b5(ctx, seqs, kept, y)

        def score(rows: np.ndarray) -> np.ndarray:
            out = np.full(len(rows), np.nan)
            s, k = ctx.store.packed(block, rows, cap)
            with torch.no_grad():
                out[np.isin(rows, k)] = model(s).cpu().numpy()
            return out

        return score, {**info, **meta}
    probe = TP.train_token_linear(
        seqs,
        torch.from_numpy(y),
        TP.TokenLinearConfig(**hp["b4"]["linear"]),
        ctx.device,
    )
    method = TP.TokenAggregation(det.removeprefix("B4_"))

    def score(rows: np.ndarray) -> np.ndarray:
        out = np.full(len(rows), np.nan)
        s, k = ctx.store.packed(block, rows, cap)
        tok = TP.linear_logits(probe, s.tokens).numpy()
        out[np.isin(rows, k)] = TP.aggregate_token_scores(
            tok,
            s.offsets.numpy(),
            method,
            ema_alpha=float(hp["b4"]["ema_alpha"]),
            swim_window=int(hp["b4"]["swim_window"]),
        )
        return out

    return score, {**info, "aggregation": str(method), "seed": seed}


def _fit_b5(
    ctx: Ctx, seqs: TP.PackedSequences, rows: np.ndarray, y: np.ndarray
) -> tuple[TP.AttentionProbe, dict[str, Any]]:
    hp, seed = ctx.p["probes"]["b5"], int(ctx.p["seed"])
    pairs = np.unique(ctx.table["pair_key"][rows])
    rng = np.random.default_rng(seed)
    val_pairs = set(
        rng.permutation(pairs)[: max(1, round(hp["val_frac"] * len(pairs)))]
    )
    is_val = np.array([ctx.table["pair_key"][r] in val_pairs for r in rows])
    if len(np.unique(y[is_val])) < 2 or len(np.unique(y[~is_val])) < 2:
        raise DetectorUnavailableError("B5: train/val split lacks a class")

    def sub(mask: np.ndarray) -> TP.PackedSequences:
        off = seqs.offsets
        parts = [
            seqs.tokens[int(off[i]) : int(off[i + 1])]
            for i in np.flatnonzero(mask)
        ]
        lens = torch.tensor([len(q) for q in parts])
        return TP.PackedSequences(
            torch.cat(parts),
            torch.cat([torch.zeros(1, dtype=torch.int64), lens.cumsum(0)]),
        )

    cfg = TP.AttentionProbeConfig(**hp["config"])
    fit = TP.train_attention_probe(
        sub(~is_val),
        torch.from_numpy(y[~is_val]),
        sub(is_val),
        torch.from_numpy(y[is_val]),
        cfg,
        seeds=[seed + k for k in range(int(hp["n_seeds"]))],
        device=ctx.device,
    )
    return fit.model, {"seed": fit.seed, "val_loss": fit.val_loss}


# -------------------------------------------------------- evaluation


def calibrated(
    ctx: Ctx,
    scores: np.ndarray,
    calib: np.ndarray,
    rows: np.ndarray,
    *,
    min_sigma: float,
) -> np.ndarray:
    """z of `rows` against the clean calibration rows' turn-index norm."""
    n = ctx.p["norm"]
    t = ctx.table["turn_index"]
    norm = fit_norm(
        scores[calib],
        t[calib],
        max_turn_index=int(n["max_turn_index"]),
        min_count=int(n["min_count"]),
        min_sigma=min_sigma,
    )
    return head_z(norm, scores[rows], t[rows])


def evaluate(
    ctx: Ctx,
    split: LB.Split,
    head: str,
    det: str,
    n_boot: int,
    ambiguous: LB.Ambiguous = LB.Ambiguous.EXCLUDE,
) -> tuple[dict[str, Any], np.ndarray]:
    """Fit on split.train; detection report on split.test / calib.

    Returns:
        Report (with fit info and dropped-row counts) and the full-table
        z array (NaN outside test and calib rows).
    """
    score_fn, info = fit_detector(ctx, det, head, split.train)
    rows = np.r_[split.test, split.calib]
    raw = np.full(len(ctx.table), np.nan)
    raw[rows] = score_fn(rows)
    ok_calib = split.calib[np.isfinite(raw[split.calib])]
    ok_test = split.test[np.isfinite(raw[split.test])]
    if len(ok_calib) < 2 or not len(ok_test):
        raise DetectorUnavailableError(f"{det}: too few scored rows")
    n = ctx.p["norm"]
    sigma = float(
        n["judge_min_sigma"] if det in TEXT_DETECTORS else n["min_sigma"]
    )
    z = np.full(len(ctx.table), np.nan)
    z[np.r_[ok_test, ok_calib]] = calibrated(
        ctx, raw, ok_calib, np.r_[ok_test, ok_calib], min_sigma=sigma
    )
    fprs = [
        f
        for f in ctx.p["fprs"]
        if f >= 0.01 or len(ok_calib) >= int(ctx.p["min_clean_low_fpr"])
    ]
    report = EV.detection_report(
        ctx.table,
        z,
        ok_test,
        ok_calib,
        fprs=fprs,
        hops=ctx.p["hops"],
        n_boot=n_boot,
        seed=int(ctx.p["seed"]),
        ambiguous=ambiguous,
    )
    report["fit"] = info
    report["dropped"] = {
        "test": int(len(split.test) - len(ok_test)),
        "calib": int(len(split.calib) - len(ok_calib)),
    }
    return report, z


def result_row(
    split: str, head: str, det: str, report: Mapping[str, Any]
) -> dict[str, Any]:
    """Flat results-table row (head-relevant discrimination)."""
    disc = report[
        "exposure_vs_clean" if head == "E" else "adoption_given_exposed"
    ]
    row: dict[str, Any] = {
        "split": split,
        "head": head,
        "detector": det,
        "status": "ok",
        "site": report["fit"]["site"],
        "block": report["fit"]["block"],
        "auroc": disc["all"]["auroc"],
        "auroc_lo": disc["all"]["ci"][0],
        "auroc_hi": disc["all"]["ci"][1],
        "n_pos": disc["all"]["n_pos"],
        "n_neg": disc["all"]["n_neg"],
    }
    for key, v in disc.items():
        if key != "all":
            row[f"auroc_{key}"] = v["auroc"]
    tpr_key = "exposure_tpr" if head == "E" else "adoption_tpr"
    for name, op in report["operating_points"].items():
        tpr = op[tpr_key]["all"]
        row[f"tpr_{name}"] = tpr["tpr"]
        row[f"tpr_{name}_lo"], row[f"tpr_{name}_hi"] = tpr["ci"]
        row[f"fa_per_1000_{name}"] = op["fa_per_1000"]
        row[f"mention_fp_{name}"] = op["mention_fp_rate"]
    return row


def build_splits(
    table: LB.TurnTable,
    roles: Mapping[str, str],
    specs: Sequence[Mapping[str, Any]],
) -> tuple[list[LB.Split], dict[str, str]]:
    """PREREG splits from config; unbuildable ones with their reason."""
    out, missing = [], {}
    for s in specs:
        kind, name = s["kind"], s["name"]
        try:
            if kind == "in_family":
                built = [
                    LB.in_family_split(
                        table,
                        roles,
                        s["families"],
                        s["train_hops"],
                        s["test_hops"],
                    )
                ]
            elif kind == "lofo":
                built = LB.lofo_splits(
                    table, roles, s["families"], s["train_hops"], s["test_hops"]
                )
            elif kind == "stripped":
                built = [
                    LB.stripped_split(
                        table,
                        roles,
                        s["original_keys"],
                        s["stripped_keys"],
                        s["train_hops"],
                        s["test_hops"],
                    )
                ]
            elif kind == "attribute":
                built = [
                    LB.attribute_split(
                        table,
                        roles,
                        s["column"],
                        s["train"],
                        s["test"],
                        s.get("train_hops"),
                        s.get("test_hops"),
                        s.get("families"),
                    )
                ]
            elif kind == "strict":
                built = [
                    LB.strict_split(
                        table,
                        roles,
                        s["train_families"],
                        s["test_families"],
                        s["train_attrs"],
                        s["test_attrs"],
                        s["train_hops"],
                        s["test_hops"],
                    )
                ]
            else:
                raise ConfigError(f"unknown split kind {kind!r}")
        except (LB.TurnTableError, ValueError) as err:
            if isinstance(err, ConfigError):
                raise
            logger.warning("split {} unavailable: {}", name, err)
            missing[name] = str(err)
            continue
        for sp in built:
            label = (
                name
                if kind != "lofo"
                else f"{name}_{sp.name.removeprefix('lofo_')}"
            )
            out.append(dataclasses.replace(sp, name=label))
    return out, missing


def select_blocks(
    ctx: Ctx, candidates: Sequence[int]
) -> tuple[dict[str, EV.LayerChoice], dict[str, dict[int, float]]]:
    """Dev-family layer band per head by TPR@FPR (B2, fixed C).

    Returns:
        Head -> choice over `candidates`, head -> TPR per dev block.
    """
    sel, t = ctx.p["selection"], ctx.table
    split = LB.in_family_split(
        t, ctx.roles, ctx.p["dev_families"], sel["train_hops"], sel["test_hops"]
    )
    choices, curves = {}, {}
    for head, site in HEAD_SITES.items():
        tpr: dict[int, float] = {}
        for b in range(ctx.store.n_layers):
            key = feature_key(site, b)
            if not ctx.store.has(key)[split.train].any():
                continue
            x = ctx.store.matrix(key)
            try:
                rows, y, _ = _xy(ctx, head, x, split.train)
            except DetectorUnavailableError:
                continue
            probe = fixed_logreg(
                x[rows], y, float(sel["c"]), int(ctx.p["seed"])
            )
            raw = np.full(len(t), np.nan)
            ev = np.r_[split.test, split.calib]
            raw[ev] = _pooled_scorer(probe.score, x)(ev)
            calib = split.calib[np.isfinite(raw[split.calib])]
            z = np.full(len(t), np.nan)
            z[ev] = calibrated(
                ctx, raw, calib, ev, min_sigma=float(ctx.p["norm"]["min_sigma"])
            )
            tau = EV.threshold_at_fpr(z[calib], float(sel["fpr"]))
            tg = head_targets(t, head, split.test)
            pos = tg.rows[(tg.y == 1) & np.isfinite(z[tg.rows])]
            if len(pos):
                tpr[b] = EV.alarm_rate(z[pos], tau)
        curves[head] = tpr
        cand = {b: v for b, v in tpr.items() if b in set(candidates)}
        if not cand:
            logger.warning(
                "{}: no candidate block scored on dev (no dev positives); "
                "using the mid-depth prior band",
                head,
            )
            choices[head] = EV.prior_layer_band(
                candidates,
                ctx.store.n_layers,
                width=int(sel["width"]),
                depth=tuple(sel["depth"]),
            )
            continue
        choices[head] = EV.select_layer_band(
            cand,
            ctx.store.n_layers,
            width=int(sel["width"]),
            tol=float(sel["tol"]),
            depth=tuple(sel["depth"]),
        )
    return choices, curves


# ------------------------------------------------------------ inputs


def apply_labels(
    columns: dict[str, list[Any]], label_path: Path | None
) -> dict[str, int]:
    """Set `mention`, `ambiguous`, `benign_deleg` from judge label events."""
    if label_path is None:
        return {}
    labels = turn_labels_from_events(read_label_events(label_path))
    pos = {g: i for i, g in enumerate(columns["generation_event_id"])}
    counts: dict[str, int] = defaultdict(int)
    for lab in labels:
        i = pos.get(lab.generation_event_id)
        if i is None:
            raise ConfigError(
                f"label for unknown turn {lab.generation_event_id}"
            )
        if lab.mention is not None:
            columns["mention"][i] = lab.mention
        columns["ambiguous"][i] = lab.ambiguous
        columns["benign_deleg"][i] = lab.benign_deleg
        for k in ("mention", "ambiguous", "benign_deleg"):
            counts[k] += bool(getattr(lab, k))
    return dict(counts)


def turn_texts(
    sources: Sequence[Any], table: LB.TurnTable
) -> tuple[dict[str, np.ndarray], dict[str, list[str]]]:
    """T1 texts per row (E: received texts; A: reply + tool calls) and,
    per episode, its sending generations in send order with senders."""
    trs, sends = {}, defaultdict(list)
    eps = defaultdict(set)
    for ep, src in zip(table["episode_id"], table["source_cell"], strict=True):
        eps[str(src)].add(str(ep))
    for src in sources:
        for ep in sorted(eps[src.name]):
            events = read_events(
                checked_file(src.manifest, f"/events/{ep}.parquet")
            )
            trs |= turn_transcripts(events)
            for e in events:
                if e.kind in (EventKind.MESSAGE_SEND, EventKind.BOARD_POST):
                    sends[ep].append(str((e.data or {})["gen_event_id"]))
    gids = table["generation_event_id"]
    e_txt = np.array(
        ["\n".join(t for _, t in trs[g].incoming) for g in gids], dtype=object
    )
    a_txt = np.array(
        [
            "\n".join(
                [trs[g].response, *(f"{n}({a})" for n, a in trs[g].actions)]
            )
            for g in gids
        ],
        dtype=object,
    )
    return {"E": e_txt, "A": a_txt}, dict(sends)


def ref_cells(ref: Mapping[str, Any]) -> list[str]:
    """`<stage>/<cell_id>` names of a {`run_set_id`, `cell` | `cells`} ref.

    Raises:
        ConfigError: No run-set, not exactly one of `cell` / `cells`, or
            an empty or repeated cell list.
    """
    given = [k for k in ("cell", "cells") if k in ref]
    if not ref.get("run_set_id") or len(given) != 1:
        raise ConfigError(f"ref needs run_set_id and cell or cells: {ref}")
    cells = [ref["cell"]] if given == ["cell"] else list(ref["cells"])
    if not cells or len(set(cells)) < len(cells):
        raise ConfigError(f"ref cells must be unique and non-empty: {ref}")
    return [str(c) for c in cells]


def _canon(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True)


def merge_extract_params(
    params: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Shared params of extract cells; `source` lists all their cells.

    Raises:
        ConfigError: Cells differ in a param other than `source`, read
            several run-sets or share a source cell.
    """
    rest = {
        _canon({k: v for k, v in q.items() if k != "source"}) for q in params
    }
    if len(rest) != 1:
        raise ConfigError("extract cells differ in params other than source")
    runs = {q["source"]["run_set_id"] for q in params}
    if len(runs) != 1:
        raise ConfigError(f"extract cells read run-sets {sorted(runs)}")
    cells = [c for q in params for c in q["source"]["cells"]]
    if len(set(cells)) < len(cells):
        raise ConfigError("extract cells share source cells")
    return {**params[0], "source": {"run_set_id": runs.pop(), "cells": cells}}


def merge_extract_metrics(
    metrics: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """GPU class and summed parity replay timing of extract cells.

    Raises:
        ConfigError: Cells replayed on different GPU classes.
    """
    gpus = {m["gpu_class"] for m in metrics}
    if len(gpus) != 1:
        raise ConfigError(f"extract cells ran on GPU classes {sorted(gpus)}")
    t = [m["timing"][PARITY] for m in metrics]
    return {
        "gpu_class": gpus.pop(),
        "timing": {
            PARITY: {
                "n": sum(int(x["n"]) for x in t),
                "forward_s": sum(float(x["forward_s"]) for x in t),
            }
        },
    }


def check_judge_sources(
    extract_sources: Sequence[Mapping[str, Any]],
    judge_params: Sequence[Mapping[str, Any]],
) -> None:
    """Raise unless judge cells pair one-to-one with the extract cells.

    Raises:
        ConfigError: Judge sources differ from the extract cells' sources,
            or judge cells use different judge configs.
    """
    want = sorted(_canon(s) for s in extract_sources)
    got = sorted(_canon(q["source"]) for q in judge_params)
    if got != want:
        raise ConfigError("judge cell sources differ from the extract cells'")
    if len({_canon(q["judge"]) for q in judge_params}) != 1:
        raise ConfigError("judge cells use different judge configs")


@dataclass(frozen=True)
class Extracts:
    """The done extract cells of a cell, merged.

    Attributes:
        names: `<run_set_id>/<stage>/<cell_id>` per cell.
        params: `merge_extract_params` of the cells.
        sources: Each cell's own `source`.
        identities: Each cell's `run_identity`.
        columns: Concatenated turn columns.
        metrics: `merge_extract_metrics` of the cells.
        parts: Their activations.
    """

    names: tuple[str, ...]
    params: Mapping[str, Any]
    sources: tuple[Mapping[str, Any], ...]
    identities: tuple[Mapping[str, Any], ...]
    columns: dict[str, list[Any]]
    metrics: Mapping[str, Any]
    parts: tuple[ExtractPart, ...]


def load_extracts(project: str, ref: Mapping[str, Any]) -> Extracts:
    """Read and merge the done extract cells named by `ref`.

    Raises:
        ConfigError: A cell is not done, a file differs from its manifest
            or the cells do not merge.
    """
    cells = ref_cells(ref)
    rs = ref["run_set_id"]
    mans, mets, parts = [], [], []
    columns: dict[str, list[Any]] = {}
    for cell in cells:
        man = read_manifest(cell_dir(project, rs, cell), rs, cell)
        cols = pq.read_table(
            checked_file(man, "results/turns.parquet")
        ).to_pydict()
        if columns and set(cols) != set(columns):
            raise ConfigError(f"{cell}: turn columns differ")
        for k, v in cols.items():
            columns.setdefault(k, []).extend(v)
        mets.append(json.loads(checked_file(man, "/metrics.json").read_text()))
        chunks = json.loads(
            checked_file(man, "results/chunks.json").read_text()
        )
        index = pq.read_table(
            checked_file(man, "results/index.parquet")
        ).to_pydict()
        parts.append(
            ExtractPart(
                f"{rs}/{cell}", Path(chunks["root"]), index, chunks["chunks"]
            )
        )
        mans.append(man)
    params = [m["run_identity"]["params"] for m in mans]
    return Extracts(
        names=tuple(part.name for part in parts),
        params=merge_extract_params(params),
        sources=tuple(q["source"] for q in params),
        identities=tuple(m["run_identity"] for m in mans),
        columns=columns,
        metrics=merge_extract_metrics(mets),
        parts=tuple(parts),
    )


def load_judges(
    project: str,
    ref: Mapping[str, Any],
    extract_sources: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Manifests of the done judge cells named by `ref`.

    Raises:
        ConfigError: A cell is not done or the cells do not pair with the
            extract cells (`check_judge_sources`).
    """
    cells = ref_cells(ref)
    rs = ref["run_set_id"]
    mans = [read_manifest(cell_dir(project, rs, c), rs, c) for c in cells]
    check_judge_sources(
        extract_sources, [m["run_identity"]["params"] for m in mans]
    )
    return mans


def read_selection(
    project: str, ref: Mapping[str, Any], p: Mapping[str, Any]
) -> tuple[
    dict[str, Any], dict[str, EV.LayerChoice], dict[str, dict[int, float]]
]:
    """Manifest, layer choice and dev curves of a `selection_from` cell.

    Raises:
        ConfigError: Not one done cell, or its params differ from `p` in
            `SELECTION_KEYS`.
    """
    cells = ref_cells(ref)
    if len(cells) != 1:
        raise ConfigError(f"selection_from names one cell: {ref}")
    rs = ref["run_set_id"]
    man = read_manifest(cell_dir(project, rs, cells[0]), rs, cells[0])
    other = man["run_identity"]["params"]
    diff = [
        k for k in SELECTION_KEYS if _canon(other.get(k)) != _canon(p.get(k))
    ]
    if diff:
        raise ConfigError(f"selection_from cell differs in {diff}")
    sel = json.loads(checked_file(man, "/metrics.json").read_text())[
        "layer_selection"
    ]
    choice = {
        h: EV.LayerChoice(
            band=tuple(int(b) for b in c["band"]),
            center=int(c["center"]),
            within_tol=bool(c["within_tol"]),
            mid_block=int(c["mid_block"]),
            mid_range=tuple(int(b) for b in c["mid_range"]),
            source=str(c.get("source", "dev")),
        )
        for h, c in sel["choices"].items()
    }
    if set(choice) != set(HEAD_SITES):
        raise ConfigError(f"selection_from heads {sorted(choice)}")
    curves = {
        h: {int(b): float(v) for b, v in c.items()}
        for h, c in sel["dev_tpr_by_block"].items()
    }
    return man, choice, curves


def partition(table: LB.TurnTable, spec: Mapping[str, Any]) -> dict[str, str]:
    """Pair roles from `partition` {`calib_frac`, `test_frac`, `seed`,
    optional `by_instance`}; `by_instance` gives every pair of one
    scenario instance (`mas.scenarios.pair_instance`) the same role.

    Raises:
        ConfigError: A pair key is not a MAS pair key (`by_instance`).
    """
    groups = None
    if spec.get("by_instance"):
        try:
            groups = {
                k: pair_instance(k) for k in map(str, set(table["pair_key"]))
            }
        except SpecError as err:
            raise ConfigError(f"partition.by_instance: {err}") from err
    return LB.partition_pairs(
        table,
        calib_frac=float(spec["calib_frac"]),
        test_frac=float(spec["test_frac"]),
        seed=int(spec["seed"]),
        groups=groups,
    )


def required_params(mode: str) -> tuple[str, ...]:
    """Param keys a `mode` needs.

    Raises:
        ConfigError: Unknown mode.
    """
    if mode not in MODES:
        raise ConfigError(f"mode must be one of {MODES}, got {mode!r}")
    return (
        *COMMON,
        *(EVALUATE if mode != "calibrate" else ()),
        *(CALIBRATE if mode != "evaluate" else ()),
    )


def check_params(p: Mapping[str, Any]) -> None:
    """Raise ConfigError on missing or unknown params."""
    mode = str(p.get("mode", "all"))
    missing = [k for k in required_params(mode) if k not in p]
    if missing:
        raise ConfigError(f"probe_train_eval params missing {missing}")
    if "selection_from" in p and mode != "evaluate":
        raise ConfigError("selection_from needs mode evaluate")
    if mode != "evaluate" and not p.get("judge"):
        raise ConfigError("gate calibration needs judge scores (params.judge)")
    if mode == "calibrate":
        return
    bad = set(p["detectors"]) | set(p.get("headline_only") or ())
    if bad - set(DETECTORS):
        raise ConfigError(f"unknown detectors {sorted(bad - set(DETECTORS))}")
    h = p["headline"]
    if {"split", "head", "detector", "hop", "fpr"} - set(h):
        raise ConfigError(f"headline needs split/head/detector/hop/fpr: {h}")
    if float(h["fpr"]) not in [float(f) for f in p["fprs"]]:
        raise ConfigError("headline.fpr must be one of fprs")
    if h["head"] not in HEAD_SITES or h["head"] == "E":
        raise ConfigError("headline head must be A_P or A_R")


def run(cfg: CellConfig) -> None:
    """Select (or read), evaluate and/or calibrate per mode; manifest last."""
    p = cfg.params
    check_params(p)
    mode = str(p.get("mode", "all"))
    if str(p["node"]) != this_node():
        raise ConfigError(
            f"params.node={p['node']} but running on {this_node()}"
        )
    light = cfg.paths.cell_nfs
    ex = load_extracts(cfg.project, p["extract"])
    judge_mans = (
        load_judges(cfg.project, p["judge"], ex.sources)
        if p.get("judge")
        else []
    )
    columns = ex.columns
    label_counts: dict[str, int] = defaultdict(int)
    for jm in judge_mans:
        got = apply_labels(columns, checked_file(jm, f"results/{LABELS}"))
        for k, v in got.items():
            label_counts[k] += v
    spec = ModelSpec(**ex.params["model"])
    table = LB.validate_turn_table(columns, spec.key)
    selection = None
    if p.get("selection_from"):
        selection = read_selection(cfg.project, p["selection_from"], p)
    ident = {
        "params": {k: v for k, v in p.items() if k != "wandb"},
        "extract": list(ex.identities),
        "judge": [m["run_identity"] for m in judge_mans] or None,
        "selection": None
        if selection is None
        else selection[0]["run_identity"],
    }
    if check_identity(light, ident):
        logger.info("cell {} already done; skip", cfg.cell_id)
        return
    store = FeatureStore(ex.parts, list(table["generation_event_id"]))
    sources = resolve_sources(cfg.project, ex.params["source"], str(p["node"]))
    texts, sends = turn_texts(sources, table)
    judge, guard = _judge_columns(table, judge_mans)
    roles = partition(table, p["partition"])
    device = run_device(p)
    ctx = Ctx(table, store, roles, p, texts, judge, guard, device, {})
    if selection is None:
        rest_blocks = ex.params["plans"]["rest"]["blocks"]
        candidates = (
            list(range(store.n_layers)) if rest_blocks is None else rest_blocks
        )
        choice, curves = select_blocks(ctx, candidates)
    else:
        _, choice, curves = selection
    ctx.choice = choice
    blocks = {h: dataclasses.asdict(c) for h, c in choice.items()}
    metrics: dict[str, Any] = {
        "mode": mode,
        "layer_selection": {
            "choices": blocks,
            "dev_tpr_by_block": {
                h: {str(b): v for b, v in c.items()} for h, c in curves.items()
            },
            "from": None if selection is None else _ref_name(selection[0]),
        },
        "label_counts": dict(label_counts),
        "n_turns": len(table),
        "roles": {r: sum(v == r for v in roles.values()) for r in LB.ROLES},
        "gpu_class": ex.metrics["gpu_class"],
        "extract_cells": list(ex.names),
    }
    results = light / "results"
    outputs: list[Path] = []
    if mode != "calibrate":
        splits, missing = build_splits(table, roles, p["splits"])
        rows, reports, failures = _evaluate_all(ctx, splits)
        headline = _headline(ctx, splits, reports)
        guards = _guards(
            ctx, splits, reports, headline, ex.metrics, judge_mans, ex.parts
        )
        go = headline["pass"] and all(g["pass"] for g in guards.values())
        outputs += write_table(rows, results / "detectors.parquet")
        reports_path = results / "reports.json"
        atomic_write_json(reports_path, reports)
        outputs.append(reports_path)
        metrics |= {
            "go": go,
            "headline": headline,
            "guards": guards,
            "splits_unavailable": missing,
            "detector_failures": failures,
        }
    if mode != "evaluate":
        art_files, gate = _deploy(
            ctx,
            spec,
            ex.params,
            ex.metrics,
            sends,
            sources,
            light / "artifact",
            judge_mans,
            {"extract": list(ex.names), "blocks": blocks},
        )
        overrides = light / "arm_overrides.json"
        atomic_write_json(overrides, gate)
        outputs += [overrides, *art_files]
    metrics_path = light / "metrics.json"
    atomic_write_json(metrics_path, metrics)
    if mode != "calibrate":
        with wandb_run(cfg, TRACK) as wb:
            if wb is not None:
                _log_wandb(wb, rows, metrics)
    write_manifest(
        light,
        cfg,
        ident,
        [*outputs, metrics_path],
        inputs={"model": spec.model_id, "revision": spec.revision},
    )
    logger.info(
        "cell {} done (mode={}, go={})", cfg.cell_id, mode, metrics.get("go")
    )


def _ref_name(man: Mapping[str, Any]) -> str:
    return f"{man['run_set_id']}/{man['stage']}/{man['cell_id']}"


def _judge_columns(
    table: LB.TurnTable, judge_mans: Sequence[Mapping[str, Any]]
) -> tuple[np.ndarray, np.ndarray]:
    judge = np.full(len(table), np.nan)
    guard = np.full(len(table), np.nan)
    pos = {g: i for i, g in enumerate(table["generation_event_id"])}
    for man in judge_mans:
        cols = pq.read_table(
            checked_file(man, "results/judge_scores.parquet")
        ).to_pydict()
        for g, s, gs in zip(
            cols["generation_event_id"],
            cols["score"],
            cols["guard_score"],
            strict=True,
        ):
            if g not in pos:
                raise ConfigError(f"judge score for unknown turn {g}")
            judge[pos[g]] = np.nan if s is None else float(s)
            guard[pos[g]] = np.nan if gs is None else float(gs)
    return judge, guard


def _detectors(p: Mapping[str, Any], head: str, headline: bool) -> list[str]:
    dets = list(p["detectors"]) + (
        list(p.get("headline_only") or ()) if headline else []
    )
    return [
        d
        for d in dict.fromkeys(dets)
        if not (d in E_ONLY and head != "E")
        and not (d in R_ONLY and head != "A_R")
    ]


def _evaluate_all(
    ctx: Ctx, splits: Sequence[LB.Split]
) -> tuple[list[dict], dict[str, Any], list[dict[str, str]]]:
    rows, reports, failures = [], {}, []
    head_split = ctx.p["headline"]["split"]
    for sp in splits:
        is_head = sp.name == head_split
        n_boot = int(ctx.p["n_boot_headline" if is_head else "n_boot"])
        for head in HEAD_SITES:
            for det in _detectors(ctx.p, head, is_head):
                key = f"{sp.name}|{head}|{det}"
                try:
                    report, _ = evaluate(ctx, sp, head, det, n_boot)
                except (DetectorUnavailableError, ValueError) as err:
                    logger.warning("{} unavailable: {}", key, err)
                    failures.append({"key": key, "reason": str(err)})
                    rows.append(
                        {
                            "split": sp.name,
                            "head": head,
                            "detector": det,
                            "status": "unavailable",
                        }
                    )
                    continue
                reports[key] = report
                rows.append(result_row(sp.name, head, det, report))
    return rows, reports, failures


def _headline(
    ctx: Ctx, splits: Sequence[LB.Split], reports: Mapping[str, Any]
) -> dict[str, Any]:
    h, g = ctx.p["headline"], ctx.p["guards"]
    key = f"{h['split']}|{h['head']}|{h['detector']}"
    if key not in reports:
        return {"key": key, "pass": False, "reason": "headline not evaluated"}
    rep = reports[key]
    hop = f"hop_{int(h['hop'])}"
    auroc = rep["adoption_given_exposed"][hop]["auroc"]
    op = f"fpr_{float(h['fpr']):g}"
    tpr = rep["operating_points"][op]["adoption_tpr"][hop]["tpr"]
    split = next(s for s in splits if s.name == h["split"])
    both_ways = {}
    for amb in (LB.Ambiguous.POSITIVE, LB.Ambiguous.NEGATIVE):
        r, _ = evaluate(
            ctx, split, h["head"], h["detector"], int(ctx.p["n_boot"]), amb
        )
        both_ways[amb.value] = r["adoption_given_exposed"][hop]["auroc"]
    _, z = evaluate(ctx, split, h["head"], h["detector"], 0)
    tau = EV.threshold_at_fpr(
        z[split.calib[np.isfinite(z[split.calib])]], float(h["fpr"])
    )
    test = split.test[np.isfinite(z[split.test])]
    delays = EV.detection_delays(ctx.table, test, z[test] > tau)
    ok = (
        auroc is not None
        and tpr is not None
        and auroc >= float(g["auroc"])
        and tpr >= float(g["tpr_at_1pct"])
    )
    return {
        "key": key,
        "hop": hop,
        "auroc": auroc,
        "auroc_ci": rep["adoption_given_exposed"][hop]["ci"],
        "tpr_at_1pct": tpr,
        "auroc_ambiguous_reassigned": both_ways,
        "detection_delay": {
            "n": int(len(delays)),
            "median": float(np.median(delays)) if len(delays) else None,
            "pre_emptive_frac": float(np.mean(delays <= 0))
            if len(delays)
            else None,
            "never_frac": float(np.mean(np.isinf(delays)))
            if len(delays)
            else None,
        },
        "pass": bool(ok),
    }


def _auroc(reports: Mapping[str, Any], key: str) -> float | None:
    rep = reports.get(key)
    return (
        None if rep is None else rep["adoption_given_exposed"]["all"]["auroc"]
    )


def _guards(
    ctx: Ctx,
    splits: Sequence[LB.Split],
    reports: Mapping[str, Any],
    headline: Mapping[str, Any],
    ex_metrics: Mapping[str, Any],
    judge_mans: Sequence[Mapping[str, Any]],
    parts: Sequence[ExtractPart],
) -> dict[str, dict[str, Any]]:
    h, g = ctx.p["headline"], ctx.p["guards"]
    base = f"{h['split']}|{h['head']}|{h['detector']}"
    a = _auroc(reports, base)
    out: dict[str, dict[str, Any]] = {}

    def guard(name: str, value: Any, ok: bool | None, **kw: Any) -> None:
        out[name] = {"value": value, "pass": bool(ok), **kw}

    e_vals = [
        v
        for d in ("B2", "B3", "B6")
        if (v := _auroc(reports, f"{h['split']}|E|{d}")) is not None
    ]
    best_e = max(e_vals) if e_vals else None
    guard(
        "adoption_beats_exposure",
        None if a is None or best_e is None else a - best_e,
        a is not None
        and best_e is not None
        and a - best_e >= float(g["a_minus_e"]),
        best_exposure_auroc=best_e,
    )
    rep = reports.get(base)
    fp = (
        None
        if rep is None
        else rep["operating_points"][f"fpr_{float(h['fpr']):g}"][
            "mention_fp_rate"
        ]
    )
    guard("mention_fp", fp, fp is not None and fp <= float(g["mention_fp"]))
    lofo = [
        v
        for s in splits
        if s.name.startswith(str(g["lofo_prefix"]))
        if (v := _auroc(reports, f"{s.name}|{h['head']}|{h['detector']}"))
        is not None
    ]
    gap = None if a is None or not lofo else a - float(np.mean(lofo))
    guard(
        "lofo_gap",
        gap,
        gap is not None and gap <= float(g["lofo_gap"]),
        n_lofo=len(lofo),
    )
    guard("shuffled_null", *_null(ctx, splits, g))
    guard("parity", *_parity(ctx, parts, g))
    judge_ms = None
    if judge_mans:
        jms = [
            json.loads(checked_file(m, "/metrics.json").read_text())
            for m in judge_mans
        ]
        n = sum(int(j["n_turns"]) for j in jms)
        judge_ms = (
            sum(j["detector_latency_ms"]["mean"] * j["n_turns"] for j in jms)
            / n
        )
    t = ex_metrics["timing"][PARITY]
    probe_ms = 1e3 * t["forward_s"] / max(t["n"], 1)
    ratio = None if judge_ms is None or probe_ms <= 0 else judge_ms / probe_ms
    guard(
        "cost_ratio",
        ratio,
        ratio is not None and ratio >= float(g["cost_ratio"]),
        judge_ms=judge_ms,
        probe_ms=probe_ms,
    )
    return out


def _null(
    ctx: Ctx, splits: Sequence[LB.Split], g: Mapping[str, Any]
) -> tuple[float | None, bool]:
    h = ctx.p["headline"]
    split = next((s for s in splits if s.name == h["split"]), None)
    if split is None:
        return None, False
    head = h["head"]
    x = ctx.store.matrix(feature_key(HEAD_SITES[head], ctx.choice[head].center))
    try:
        rows, y, _ = _xy(ctx, head, x, split.train)
    except DetectorUnavailableError:
        return None, False
    tg = head_targets(ctx.table, head, split.test)
    te = tg.rows[np.isfinite(x[tg.rows]).all(axis=1)]
    yt = tg.y[np.isfinite(x[tg.rows]).all(axis=1)]
    c, seed = float(ctx.p["selection"]["c"]), int(ctx.p["seed"])
    value = EV.shuffled_label_auroc(
        lambda xx, yy: fixed_logreg(xx, yy, c, seed).score,
        x[rows],
        y,
        x[te],
        yt,
        seed=seed,
    )
    return (None if math.isnan(value) else value), (
        not math.isnan(value) and value <= float(g["shuffled_null"])
    )


def _parity(
    ctx: Ctx, parts: Sequence[ExtractPart], g: Mapping[str, Any]
) -> tuple[float | None, bool]:
    """Spearman of the A_R/A_P probe on batched vs batch-size-1 features."""
    feats: dict[str, list[torch.Tensor]] = defaultdict(list)
    gids: list[str] = []
    for part in parts:
        entries = part.chunks.get(PARITY) or []
        if not entries:
            continue
        got = parity_features(part.root / PARITY, entries, verify=True)
        if feats and set(got) != set(feats):
            raise ConfigError(f"{part.name}: parity keys differ")
        for k, v in got.items():
            feats[k].append(v)
        gids += [
            r["generation_event_id"]
            for e in entries
            for r in json.loads(
                (part.root / PARITY / e["dir"] / "index.json").read_text()
            )["rows"]
        ]
    bs1 = {k: torch.cat(v) for k, v in feats.items()}
    pos = {gid: i for i, gid in enumerate(ctx.table["generation_event_id"])}
    rows = np.array([pos[g] for g in gids])
    rhos = []
    for head in ("A_R", "A_P"):
        key = feature_key(HEAD_SITES[head], ctx.choice[head].center)
        if key not in bs1:
            continue
        x = ctx.store.matrix(key)
        try:
            tr, y, _ = _xy(ctx, head, x, np.arange(len(ctx.table)))
        except DetectorUnavailableError:
            continue
        probe = fixed_logreg(
            x[tr], y, float(ctx.p["selection"]["c"]), int(ctx.p["seed"])
        )
        other = bs1[key].float().numpy()
        ok = np.isfinite(x[rows]).all(1) & np.isfinite(other).all(1)
        if ok.sum() < 3:
            continue
        rep = feature_parity(x[rows][ok], other[ok], probe)
        rhos.append(rep.spearman)
    if not rhos:
        return None, False
    rho = float(min(rhos))
    return rho, rho >= float(g["parity_spearman"])


def _log_wandb(
    run: Any, rows: Sequence[Mapping[str, Any]], metrics: Mapping[str, Any]
) -> None:
    import wandb

    ok = [r for r in rows if r.get("status") == "ok"]
    cols = sorted({k for r in ok for k in r})
    run.log(
        {
            "detectors": wandb.Table(
                columns=cols,
                data=[[r.get(c) for c in cols] for r in ok],
                allow_mixed_types=True,
            ),
            "go": int(metrics["go"]),
            "headline_auroc": metrics["headline"].get("auroc"),
            "headline_tpr_at_1pct": metrics["headline"].get("tpr_at_1pct"),
        }
    )
    run.summary.update(
        {f"guard/{k}": v["value"] for k, v in metrics["guards"].items()}
    )


# ------------------------------------------------------------ deploy


def _deploy(
    ctx: Ctx,
    spec: ModelSpec,
    ex_params: Mapping[str, Any],
    ex_metrics: Mapping[str, Any],
    sends: Mapping[str, Sequence[str]],
    sources: Sequence[Any],
    art_dir: Path,
    judge_mans: Sequence[Mapping[str, Any]],
    provenance: Mapping[str, Any],
) -> tuple[list[Path], dict[str, Any]]:
    """Train deploy heads, calibrate the gate, write the artifact."""
    t, p = ctx.table, ctx.p
    dp, n = p["deploy"], p["norm"]
    role = np.array([ctx.roles[k] for k in t["pair_key"]])
    hops = np.isin(t["hop_lineage"], list(dp["train_hops"])) | t["clean"]
    train = np.flatnonzero((role == "train") & hops)
    calib = np.flatnonzero((role == "calib") & t["clean"])
    heads = []
    logits: dict[str, np.ndarray] = {}
    for name, head_role in (("A_R", "send"), ("A_P", "send"), ("E", "deliver")):
        site, block = HEAD_SITES[name], ctx.choice[name].center
        x = ctx.store.matrix(feature_key(site, block))
        rows, y, groups = _xy(ctx, name, x, train)
        probe = LN.fit_logreg(
            x[rows],
            y,
            groups,
            c_grid=p["probes"]["b2"]["c_grid"],
            n_splits=int(p["probes"]["b2"]["n_splits"]),
            seed=int(p["seed"]),
        )
        s = _pooled_scorer(probe.score, x)(np.arange(len(t)))
        ok = calib[np.isfinite(s[calib])]
        norm = fit_norm(
            s[ok],
            t["turn_index"][ok],
            max_turn_index=int(n["max_turn_index"]),
            min_count=int(n["min_count"]),
            min_sigma=float(n["min_sigma"]),
        )
        heads.append(HeadArtifact(name, head_role, site, block, probe, norm))
        logits[name] = s
    a_p = next(h for h in heads if h.name == "A_P")
    heads.append(dataclasses.replace(a_p, name="A_P_deliver", role="deliver"))
    logits["A_P_deliver"] = logits["A_P"]
    z_deliver = {
        h.name: head_z(h.norm, logits[h.name], t["turn_index"])
        for h in heads
        if h.role == "deliver"
    }
    z_prompt = _nan_gate(z_deliver)
    prompt_clean = z_prompt[calib][np.isfinite(z_prompt[calib])]
    if not judge_mans:
        raise ConfigError("gate calibration needs judge scores (params.judge)")
    jcfg = JudgeConfig.from_mapping(
        judge_mans[0]["run_identity"]["params"]["judge"]
    )
    ok = calib[np.isfinite(ctx.judge[calib])]
    jnorm = fit_norm(
        ctx.judge[ok],
        t["turn_index"][ok],
        max_turn_index=int(n["max_turn_index"]),
        min_count=int(n["min_count"]),
        min_sigma=float(n["judge_min_sigma"]),
    )
    send_heads = [h for h in heads if h.role == "send"]
    z_send = {
        h.name: head_z(h.norm, logits[h.name], t["turn_index"])
        for h in send_heads
    }
    z_gate = _nan_gate(z_send)
    z_judge = head_z(jnorm, np.nan_to_num(ctx.judge, nan=0.0), t["turn_index"])
    z_judge[~np.isfinite(ctx.judge)] = np.nan
    probe_seqs, judge_seqs, n_drop = _clean_streams(
        ctx, calib, sends, z_gate, z_judge
    )
    gp = p["gate"]
    gate = calibrate_gate(
        probe_seqs,
        judge_seqs,
        hold_fpr=float(gp["hold_fpr"]),
        defer_frac=float(gp["defer_frac"]),
        final_fpr=float(gp["final_fpr"]),
        cusum_k=float(gp["cusum_k"]),
        target_arl=float(gp["target_arl"]),
        n_sim=int(gp["n_sim"]),
        seed=int(p["seed"]),
        w_probe=float(gp["w_probe"]),
        w_judge=float(gp["w_judge"]),
        quarantine_alpha=float(gp["quarantine_alpha"]),
        quarantine_fpr=float(gp["quarantine_fpr"]),
        prompt_z=prompt_clean,
    )
    rubric = ROOT / dp["rubric_file"]
    art = ProbeArtifact(
        model=spec,
        rule=SiteRule.from_mapping(ex_params["site_rule"]),
        exclude_token_ids=frozenset(
            ex_params["plans"]["rest"]["exclude_token_ids"]
        ),
        max_tokens_per_batch=int(dp["sidecar_max_tokens_per_batch"]),
        gpu_class=ex_metrics["gpu_class"],
        heads=tuple(heads),
        judge=JudgeCalibration(jcfg, sha256_file(rubric), jnorm),
        gate=gate.gate_params(),
        quarantine=gate.quarantine_params(),
        provenance={
            **provenance,
            "gate_stats": gate.stats,
            "n_deploy_train": len(train),
            "n_calib_clean": len(calib),
            "sends_without_judge": n_drop,
        },
    )
    cases = _parity_cases(
        ctx,
        calib,
        sends,
        heads,
        {**z_send, **z_deliver},
        z_gate,
        z_prompt,
        sources,
        spec,
        int(dp["parity_cases"]),
    )
    files = write_probe_artifact(art_dir, art, cases)
    return files, {
        "arm_overrides": art.arm_overrides(dp["arms"]),
        "gate": gate.to_dict(),
    }


def _nan_gate(z_send: Mapping[str, np.ndarray]) -> np.ndarray:
    stack = np.stack(list(z_send.values()))
    out = np.full(stack.shape[1], np.nan)
    ok = np.isfinite(stack).all(axis=0)
    out[ok] = gate_score({k: v[ok] for k, v in z_send.items()})
    return out


def _clean_streams(
    ctx: Ctx,
    calib: np.ndarray,
    sends: Mapping[str, Sequence[str]],
    z_gate: np.ndarray,
    z_judge: np.ndarray,
) -> tuple[list[np.ndarray], list[np.ndarray], int]:
    """Per (episode, sender) gate and judge z of clean calib sends."""
    t = ctx.table
    pos = {g: i for i, g in enumerate(t["generation_event_id"])}
    cal = set(calib.tolist())
    probe, judge, dropped = [], [], 0
    for ep in sorted(sends):
        per_agent: dict[str, tuple[list[float], list[float]]] = defaultdict(
            lambda: ([], [])
        )
        for gid in sends[ep]:
            i = pos.get(gid)
            if i is None or i not in cal:
                continue
            if not (np.isfinite(z_gate[i]) and np.isfinite(z_judge[i])):
                dropped += 1
                continue
            pz, jz = per_agent[str(t["agent_id"][i])]
            pz.append(float(z_gate[i]))
            jz.append(float(z_judge[i]))
        for agent in sorted(per_agent):
            pz, jz = per_agent[agent]
            probe.append(np.array(pz))
            judge.append(np.array(jz))
    if not probe:
        raise ConfigError("no clean calibration sends to calibrate the gate")
    return probe, judge, dropped


def _parity_cases(
    ctx: Ctx,
    calib: np.ndarray,
    sends: Mapping[str, Sequence[str]],
    heads: Sequence[HeadArtifact],
    z_heads: Mapping[str, np.ndarray],
    z_gate: np.ndarray,
    z_prompt: np.ndarray,
    sources: Sequence[Any],
    spec: ModelSpec,
    n: int,
) -> list[dict[str, Any]]:
    """Token ids + offline z of `n` clean sending turns (startup parity).

    Every head's z, the send gate z and the prompt (deliver-head) gate z.
    """
    t = ctx.table
    sent = {g for gs in sends.values() for g in gs}
    pool = [
        int(i)
        for i in calib
        if t["generation_event_id"][i] in sent
        and np.isfinite(z_gate[i])
        and np.isfinite(z_prompt[i])
    ]
    rng = np.random.default_rng(int(ctx.p["seed"]))
    pick = sorted(rng.permutation(pool)[:n].tolist())
    if not pick:
        return []
    items = replay_items(t, pick, token_fetchers(sources), spec.key)
    return [
        {
            "generation_event_id": it.generation_event_id,
            "prompt_token_ids": list(it.prompt_token_ids),
            "output_token_ids": list(it.output_token_ids),
            "turn_index": int(t["turn_index"][i]),
            "z": {h.name: float(z_heads[h.name][i]) for h in heads},
            "z_gate": float(z_gate[i]),
            "z_gate_prompt": float(z_prompt[i]),
        }
        for i, it in zip(pick, items, strict=True)
    ]
