"""Linear probes: B1 group-centered DoM, B2 L2 logistic regression, B6 Δ-LR.

Recipes from the probes design notes §5.5-5.6. sklearn 1.9 deprecates
`penalty` (removal in 1.10): L2 is `l1_ratio=0.0`
(`sklearn/linear_model/_logistic.py`, LogisticRegression docstring).
Projections run in float32, matching the gating sidecar.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from senior_design_ai_safety.probes.labels import grouped_folds

KINDS = ("dom", "logreg", "tasktracker")


@dataclass(frozen=True)
class LinearProbe:
    """Linear score `((x - mean) / scale) @ weight + bias`.

    Attributes:
        kind: One of KINDS.
        weight: `[d]` float32.
        bias: Intercept.
        mean: `[d]` offset (clean mean for DoM, scaler mean for LR).
        scale: `[d]` divisor (LR scaler std).
        meta: JSON-able fit details (C, CV scores, cell counts).
    """

    kind: str
    weight: np.ndarray
    bias: float
    mean: np.ndarray | None = None
    scale: np.ndarray | None = None
    meta: Mapping[str, Any] = field(default_factory=dict)

    def score(self, x: np.ndarray) -> np.ndarray:
        """Score `[n, d]` features in float32."""
        x = np.asarray(x, dtype=np.float32)
        if x.ndim != 2 or x.shape[1] != self.weight.shape[0]:
            raise ValueError(
                f"expected [n, {self.weight.shape[0]}], got {x.shape}"
            )
        if self.mean is not None:
            x = x - self.mean
        if self.scale is not None:
            x = x / self.scale
        return x @ self.weight + np.float32(self.bias)

    def to_dict(self) -> dict[str, Any]:
        """Split into `arrays` (for safetensors) and `meta` (for JSON)."""
        arrays = {"weight": self.weight}
        if self.mean is not None:
            arrays["mean"] = self.mean
        if self.scale is not None:
            arrays["scale"] = self.scale
        return {
            "arrays": arrays,
            "meta": {"kind": self.kind, "bias": self.bias, **self.meta},
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> LinearProbe:
        """Inverse of `to_dict`.

        Raises:
            ValueError: On an unknown kind or inconsistent shapes.
        """
        arrays, meta = dict(d["arrays"]), dict(d["meta"])
        kind = meta.pop("kind")
        if kind not in KINDS:
            raise ValueError(f"unknown probe kind {kind!r}")
        weight = np.asarray(arrays.pop("weight"), dtype=np.float32)
        opt = {
            k: np.asarray(arrays.pop(k), dtype=np.float32)
            for k in ("mean", "scale")
            if k in arrays
        }
        if arrays:
            raise ValueError(f"unknown probe arrays {sorted(arrays)}")
        if weight.ndim != 1 or any(
            v.shape != weight.shape for v in opt.values()
        ):
            raise ValueError("probe arrays must share one [d] shape")
        return cls(
            kind=kind,
            weight=weight,
            bias=float(meta.pop("bias")),
            mean=opt.get("mean"),
            scale=opt.get("scale"),
            meta=meta,
        )


def fit_dom(
    x: np.ndarray,
    y: np.ndarray,
    cells: np.ndarray | None = None,
    clean_x: np.ndarray | None = None,
) -> LinearProbe:
    """B1: unit group-centered difference-of-means direction.

    Equal-weight mean over cells of mean(x | y=1) - mean(x | y=0); cells
    lacking a class are skipped (CounterSteer 2609.36570 §III-A). Score =
    <h - mu_clean, u> with mu_clean = mean of `clean_x` when given.

    Raises:
        ValueError: If no cell has both classes.
    """
    x, y = _xy(x, y)
    cells = np.zeros(len(y)) if cells is None else np.asarray(cells)
    if len(cells) != len(y):
        raise ValueError(f"{len(cells)} cells for {len(y)} rows")
    diffs = []
    for c in np.unique(cells):
        in_c = cells == c
        pos, neg = in_c & (y == 1), in_c & (y == 0)
        if pos.any() and neg.any():
            diffs.append(
                x[pos].mean(axis=0, dtype=np.float64)
                - x[neg].mean(axis=0, dtype=np.float64)
            )
    if not diffs:
        raise ValueError("no cell contains both classes")
    u = np.mean(diffs, axis=0)
    norm = np.linalg.norm(u)
    if norm == 0:
        raise ValueError("difference of means is zero")
    mean = None
    if clean_x is not None:
        mean = (
            np.asarray(clean_x, dtype=np.float32)
            .mean(axis=0, dtype=np.float64)
            .astype(np.float32)
        )
    return LinearProbe(
        kind="dom",
        weight=(u / norm).astype(np.float32),
        bias=0.0,
        mean=mean,
        meta={"n_cells": len(diffs), "dom_norm": float(norm)},
    )


def l2_logreg(c: float, seed: int, max_iter: int = 5000) -> LogisticRegression:
    """Class-balanced L2 LogisticRegression (lbfgs) shared by B2 and T1."""
    return LogisticRegression(
        C=c,
        l1_ratio=0.0,
        solver="lbfgs",
        max_iter=max_iter,
        class_weight="balanced",
        random_state=seed,
    )


def make_logreg(c: float, seed: int, max_iter: int = 5000) -> Pipeline:
    """B2 estimator: StandardScaler + `l2_logreg`."""
    return Pipeline(
        [("scaler", StandardScaler()), ("lr", l2_logreg(c, seed, max_iter))]
    )


def select_c(
    make_estimator: Callable[[float], Any],
    x: Any,
    y: np.ndarray,
    groups: np.ndarray,
    *,
    c_grid: Sequence[float],
    n_splits: int,
    seed: int,
) -> tuple[float, dict[float, float]]:
    """Pick C by grouped stratified CV, scored by average precision.

    Args:
        make_estimator: C -> unfitted estimator with `decision_function`.
        x: Features `[n, d]` or a sequence of texts.
        y: Labels {0, 1}.
        groups: CV groups (pair_key).
        c_grid: Candidate C values.
        n_splits: Number of folds.
        seed: Fold shuffling seed.

    Returns:
        Best C (ties -> smallest C) and mean AP per C.

    Raises:
        ValueError: If a validation fold lacks a class.
    """
    if not c_grid:
        raise ValueError("empty c_grid")
    y = np.asarray(y)
    folds = grouped_folds(y, groups, n_splits=n_splits, seed=seed)
    ap: dict[float, list[float]] = {float(c): [] for c in c_grid}
    for tr, va in folds:
        if len(np.unique(y[va])) < 2 or len(np.unique(y[tr])) < 2:
            raise ValueError("a CV fold lacks a class; use fewer folds")
        for c in ap:
            est = make_estimator(c).fit(_take(x, tr), y[tr])
            ap[c].append(
                average_precision_score(
                    y[va], est.decision_function(_take(x, va))
                )
            )
    mean_ap = {c: float(np.mean(v)) for c, v in ap.items()}
    best = max(sorted(mean_ap), key=lambda c: (mean_ap[c], -c))
    return best, mean_ap


def fit_logreg(
    x: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    *,
    c_grid: Sequence[float],
    n_splits: int,
    seed: int,
    max_iter: int = 5000,
) -> LinearProbe:
    """B2: L2 logistic regression with C chosen by grouped CV on train."""
    x, y = _xy(x, y)
    best, mean_ap = select_c(
        lambda c: make_logreg(c, seed, max_iter),
        x,
        y,
        groups,
        c_grid=c_grid,
        n_splits=n_splits,
        seed=seed,
    )
    pipe = make_logreg(best, seed, max_iter).fit(x, y)
    scaler, lr = pipe.named_steps["scaler"], pipe.named_steps["lr"]
    return LinearProbe(
        kind="logreg",
        weight=lr.coef_[0].astype(np.float32),
        bias=float(lr.intercept_[0]),
        mean=scaler.mean_.astype(np.float32),
        scale=scaler.scale_.astype(np.float32),
        meta={
            "C": best,
            "cv_ap": mean_ap[best],
            "cv_ap_by_c": {str(c): v for c, v in mean_ap.items()},
            "n_iter": int(lr.n_iter_[0]),
        },
    )


def fit_tasktracker(delta: np.ndarray, y: np.ndarray) -> LinearProbe:
    """B6: TaskTracker recipe, sklearn LogisticRegression() defaults on raw Δ.

    Defaults (C=1, L2, lbfgs, max_iter=100) as in
    `task_tracker/training/linear_probe/train_linear_model.py` @ b4fabe25.
    """
    delta, y = _xy(delta, y)
    lr = LogisticRegression().fit(delta, y)
    return LinearProbe(
        kind="tasktracker",
        weight=lr.coef_[0].astype(np.float32),
        bias=float(lr.intercept_[0]),
        meta={"C": 1.0, "n_iter": int(lr.n_iter_[0])},
    )


def _xy(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x = np.asarray(x, dtype=np.float32)
    y = np.asarray(y).astype(np.int64)
    if x.ndim != 2 or len(x) != len(y):
        raise ValueError(f"x {x.shape} and y {y.shape} do not match")
    if set(np.unique(y).tolist()) != {0, 1}:
        raise ValueError("y must contain both classes 0 and 1")
    return x, y


def _take(x: Any, idx: np.ndarray) -> Any:
    if isinstance(x, np.ndarray):
        return x[idx]
    return [x[i] for i in idx]
