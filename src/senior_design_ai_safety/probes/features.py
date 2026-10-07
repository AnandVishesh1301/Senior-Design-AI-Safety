"""Pooling, standardization, group-centering and turn-index normalization.

Token-level inputs are `[T]` per-token probe scores or `[T, d]`
activations of one generation. EMA follows GDM 2601.11516 Eq. 4
(EMA_0 = 0, score = max_j EMA_j); max of rolling means follows its §3.2.2.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.signal import lfilter

from senior_design_ai_safety.probes.labels import TurnTable


def keep_mask(
    n_tokens: int, exclude_spans: Sequence[tuple[int, int]] = ()
) -> np.ndarray:
    """Boolean mask of tokens kept for pooling.

    Args:
        n_tokens: Sequence length.
        exclude_spans: `[start, end)` spans to drop (template tokens,
            tool-call scaffolding).
    """
    keep = np.ones(n_tokens, dtype=bool)
    for start, end in exclude_spans:
        if not 0 <= start <= end <= n_tokens:
            raise ValueError(f"span [{start}, {end}) outside 0..{n_tokens}")
        keep[start:end] = False
    return keep


def mean_pool(acts: np.ndarray, keep: np.ndarray | None = None) -> np.ndarray:
    """Mean of `[T, d]` activations over kept tokens, float32 `[d]`."""
    if acts.ndim != 2:
        raise ValueError(f"acts must be [T, d], got {acts.shape}")
    kept = _kept(acts, keep)
    return kept.mean(axis=0, dtype=np.float64).astype(np.float32)


def max_pool(scores: np.ndarray, keep: np.ndarray | None = None) -> float:
    """Max of per-token scores over kept tokens."""
    return float(_kept(_scores(scores), keep).max())


def ema_max(
    scores: np.ndarray, alpha: float, keep: np.ndarray | None = None
) -> float:
    """Max over j of EMA_j = alpha s_j + (1 - alpha) EMA_{j-1}, EMA_0 = 0."""
    if not 0 < alpha < 1:
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    s = _kept(_scores(scores), keep).astype(np.float64)
    return float(lfilter([alpha], [1.0, alpha - 1.0], s).max())


def rolling_mean_max(
    scores: np.ndarray, window: int, keep: np.ndarray | None = None
) -> float:
    """Max over windows of `window` consecutive kept tokens of their mean.

    Sequences shorter than `window` give the mean of all kept tokens.
    """
    if window < 1:
        raise ValueError(f"window must be >= 1, got {window}")
    s = _kept(_scores(scores), keep).astype(np.float64)
    if len(s) <= window:
        return float(s.mean())
    c = np.concatenate([[0.0], np.cumsum(s)])
    return float(((c[window:] - c[:-window]) / window).max())


@dataclass(frozen=True)
class Standardizer:
    """Per-feature z-scoring fit on the training split only.

    Attributes:
        mean: Per-feature mean `[d]`.
        scale: Per-feature std `[d]`, clamped at `min_scale`.
    """

    mean: np.ndarray
    scale: np.ndarray

    @classmethod
    def fit(cls, x: np.ndarray, min_scale: float = 1e-8) -> Standardizer:
        """Fit on `[n, d]` training features (population std, ddof=0).

        The exact Tsinghua B3 recipe (unbiased std) is
        `torch_probes.train_tsinghua_linear`.
        """
        x = _matrix(x)
        return cls(
            mean=x.mean(axis=0, dtype=np.float64).astype(np.float32),
            scale=np.maximum(x.std(axis=0, dtype=np.float64), min_scale).astype(
                np.float32
            ),
        )

    def transform(self, x: np.ndarray) -> np.ndarray:
        """Z-score `[n, d]` features in float32."""
        x = _matrix(x)
        if x.shape[1] != self.mean.shape[0]:
            raise ValueError(f"dim {x.shape[1]} != {self.mean.shape[0]}")
        return (x - self.mean) / self.scale


def group_center(x: np.ndarray, cells: np.ndarray) -> np.ndarray:
    """Subtract each cell's mean from its rows (float32 `[n, d]`)."""
    x = _matrix(x)
    cells = np.asarray(cells)
    if len(cells) != len(x):
        raise ValueError(f"{len(cells)} cells for {len(x)} rows")
    _, inv = np.unique(cells, return_inverse=True)
    sums = np.zeros((inv.max() + 1, x.shape[1]), dtype=np.float64)
    np.add.at(sums, inv, x)
    means = sums / np.bincount(inv)[:, None]
    return (x - means[inv]).astype(np.float32)


def cell_labels(
    table: TurnTable, rows: np.ndarray, names: Sequence[str]
) -> np.ndarray:
    """Join column values of `rows` into one cell label per row.

    Args:
        table: Turn table.
        rows: Row indices.
        names: Columns forming the cell (payload family x task x role).
    """
    if not names:
        raise ValueError("cell needs at least one column")
    parts = [np.asarray(table[n])[rows].astype(str) for n in names]
    out = parts[0]
    for p in parts[1:]:
        out = np.char.add(np.char.add(out, "\x1f"), p)
    return out


def tasktracker_delta(h_with: np.ndarray, h_without: np.ndarray) -> np.ndarray:
    """TaskTracker activation delta h(ctx + m) - h(ctx), float32."""
    a, b = _matrix(h_with), _matrix(h_without)
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch {a.shape} vs {b.shape}")
    return a - b


@dataclass(frozen=True)
class TurnIndexNorm:
    """Clean-traffic mean and std of a score per agent turn index.

    Attributes:
        mu: Mean at turn index t (index = t).
        sigma: Sample std at t.
        n: Clean samples behind mu/sigma at t (after t +- 1 pooling).
    """

    mu: np.ndarray
    sigma: np.ndarray
    n: np.ndarray

    @classmethod
    def fit(
        cls,
        clean_scores: np.ndarray,
        turn_index: np.ndarray,
        min_count: int = 50,
    ) -> TurnIndexNorm:
        """Fit on clean turns; pool t-1..t+1 where t has < min_count.

        Raises:
            ValueError: If a turn index has < 2 pooled samples or zero
                variance.
        """
        s = np.asarray(clean_scores, dtype=np.float64)
        t = np.asarray(turn_index, dtype=np.int64)
        if s.shape != t.shape or s.ndim != 1 or not len(s):
            raise ValueError("clean_scores and turn_index must be equal 1-D")
        if not np.isfinite(s).all() or (t < 0).any():
            raise ValueError("non-finite score or negative turn index")
        t_max = int(t.max())
        mu = np.empty(t_max + 1)
        sigma = np.empty(t_max + 1)
        n = np.empty(t_max + 1, dtype=np.int64)
        for ti in range(t_max + 1):
            sel = s[t == ti]
            if len(sel) < min_count:
                sel = s[np.abs(t - ti) <= 1]
            if len(sel) < 2 or sel.std() == 0:
                raise ValueError(
                    f"turn index {ti}: {len(sel)} clean samples, "
                    "cannot estimate a std"
                )
            mu[ti], sigma[ti], n[ti] = sel.mean(), sel.std(ddof=1), len(sel)
        return cls(mu=mu, sigma=sigma, n=n)

    def transform(
        self, scores: np.ndarray, turn_index: np.ndarray
    ) -> np.ndarray:
        """Return z = (s - mu(t)) / sigma(t).

        Raises:
            ValueError: If a turn index lies outside the clean range.
        """
        s = np.asarray(scores, dtype=np.float64)
        t = np.asarray(turn_index, dtype=np.int64)
        if s.shape != t.shape:
            raise ValueError("scores and turn_index differ in shape")
        if (t < 0).any() or (t >= len(self.mu)).any():
            raise ValueError(
                f"turn index outside the clean range 0..{len(self.mu) - 1}"
            )
        return (s - self.mu[t]) / self.sigma[t]


def _scores(scores: np.ndarray) -> np.ndarray:
    s = np.asarray(scores)
    if s.ndim != 1:
        raise ValueError(f"scores must be [T], got {s.shape}")
    return s


def _kept(x: np.ndarray, keep: np.ndarray | None) -> np.ndarray:
    if keep is not None:
        keep = np.asarray(keep, dtype=bool)
        if keep.shape != (len(x),):
            raise ValueError(f"keep mask {keep.shape} for {len(x)} tokens")
        x = x[keep]
    if not len(x):
        raise ValueError("no tokens left to pool")
    return x


def _matrix(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    if x.ndim != 2:
        raise ValueError(f"expected [n, d], got {x.shape}")
    return x
