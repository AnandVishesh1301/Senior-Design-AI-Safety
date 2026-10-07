"""Torch activation probes B3 (Tsinghua linear), B4 (token linear), B5 (GDM).

Tensor-math module (torch, no transformers, no disk). Sources:

- B3: arXiv 2608.02657 §3.2 and `jianshuod/IPI-exposure-signal@03908cce`
  `ipi_aware/probes/training/training.py` (`_train_one_candidate`).
- B4: Apollo arXiv 2502.03407 §3.1 and `deception-detection@f8ec4010`
  `detectors.py:334-347` (StandardScaler + L2 logistic regression on all
  response tokens); aggregations from arXiv 2601.11516 §3.1.2 (EMA, alpha
  0.5, then max) and arXiv 2601.04603 §5.1 (SWiM sliding-window mean).
- B5: arXiv 2601.11516 §3.1.4, §3.2 Eqs. 7-10 and App. C (MLP 2x100 with
  ReLU, AdamW, full-batch steps, seed selection by validation loss).

Hyperparameters have no defaults here: callers pass them from configs.
B3/B4 return `probes.linear.LinearProbe` (kind "logreg", recipe in meta);
token aggregations reuse `probes.features`.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from enum import StrEnum
from typing import Any

import numpy as np
import torch
from loguru import logger
from torch import nn

from senior_design_ai_safety.probes.features import (
    ema_max,
    max_pool,
    rolling_mean_max,
)
from senior_design_ai_safety.probes.linear import LinearProbe

_NEG = -1e30


class ProbeInputError(ValueError):
    """Probe inputs are malformed (shapes, labels, offsets, configs)."""


def linear_logits(probe: LinearProbe, x: torch.Tensor) -> torch.Tensor:
    """Return float32 logits [n] of a linear probe on x's device.

    Same math as `LinearProbe.score`, in torch so the sidecar scores on GPU.
    """
    if x.ndim != 2 or x.shape[1] != probe.weight.shape[0]:
        raise ProbeInputError(
            f"expected [n, {probe.weight.shape[0]}], got {tuple(x.shape)}"
        )
    dev = x.device
    z = x.float()
    if probe.mean is not None:
        z = z - torch.as_tensor(probe.mean, dtype=torch.float32, device=dev)
    if probe.scale is not None:
        z = z / torch.as_tensor(probe.scale, dtype=torch.float32, device=dev)
    w = torch.as_tensor(probe.weight, dtype=torch.float32, device=dev)
    return z @ w + float(probe.bias)


@dataclass(frozen=True, eq=False)
class PackedSequences:
    """Variable-length token feature sequences packed along dim 0.

    Attributes:
        tokens: [N_tokens, d] features; sequence i is
            tokens[offsets[i]:offsets[i + 1]].
        offsets: [n + 1] int64, offsets[0] == 0, every length >= 1.
    """

    tokens: torch.Tensor
    offsets: torch.Tensor

    def __post_init__(self) -> None:
        if self.tokens.ndim != 2:
            raise ProbeInputError(
                f"tokens must be 2-D, got {self.tokens.shape}"
            )
        off = self.offsets
        if off.ndim != 1 or off.numel() < 2 or off.dtype != torch.int64:
            raise ProbeInputError("offsets must be 1-D int64 with >= 2 entries")
        if int(off[0]) != 0 or int(off[-1]) != self.tokens.shape[0]:
            raise ProbeInputError(
                f"offsets must span [0, {self.tokens.shape[0]}], got "
                f"[{int(off[0])}, {int(off[-1])}]"
            )
        if bool((off[1:] - off[:-1] < 1).any()):
            raise ProbeInputError("every sequence needs >= 1 token")

    @property
    def n(self) -> int:
        """The number of sequences."""
        return int(self.offsets.numel() - 1)

    @property
    def lengths(self) -> torch.Tensor:
        """Sequence lengths [n] (int64)."""
        return self.offsets[1:] - self.offsets[:-1]


def _check_labels(y: torch.Tensor, n: int) -> torch.Tensor:
    if y.ndim != 1 or y.shape[0] != n:
        raise ProbeInputError(f"labels must be [{n}], got {tuple(y.shape)}")
    yf = y.float()
    if not bool(((yf == 0) | (yf == 1)).all()):
        raise ProbeInputError("labels must be 0/1")
    if yf.min() == yf.max():
        raise ProbeInputError("labels must contain both classes")
    return yf


def _population_scaler(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """StandardScaler statistics (ddof=0; zero variance -> scale 1)."""
    mean = x.mean(0)
    std = x.std(0, unbiased=False)
    return mean, torch.where(std > 0, std, torch.ones_like(std))


def _to_linear_probe(
    weight: torch.Tensor,
    bias: float,
    mean: torch.Tensor,
    scale: torch.Tensor,
    meta: dict[str, Any],
) -> LinearProbe:
    def arr(t: torch.Tensor) -> np.ndarray:
        return t.detach().to("cpu", torch.float32).numpy().copy()

    return LinearProbe(
        kind="logreg",
        weight=arr(weight),
        bias=float(bias),
        mean=arr(mean),
        scale=arr(scale),
        meta=meta,
    )


# --------------------------------------------------------------------- B3


@dataclass(frozen=True)
class TsinghuaConfig:
    """B3 recipe; paper values: lr 1e-4, batch 64, 5 epochs, final ckpt.

    Attributes:
        lr: AdamW learning rate.
        batch_size: Minibatch size (shuffled with a seeded generator).
        epochs: Training epochs; the final checkpoint is returned.
        weight_decay: AdamW weight decay (code default 0.0).
        pos_weight_auto: BCE pos_weight = n_neg / n_pos.
        std_floor: Lower clamp of the per-feature std (code: 1e-8).
    """

    lr: float
    batch_size: int
    epochs: int
    weight_decay: float
    pos_weight_auto: bool
    std_floor: float

    def __post_init__(self) -> None:
        if self.lr <= 0 or self.batch_size < 1 or self.epochs < 1:
            raise ProbeInputError(f"invalid TsinghuaConfig: {self}")
        if self.weight_decay < 0 or self.std_floor <= 0:
            raise ProbeInputError(f"invalid TsinghuaConfig: {self}")


def train_tsinghua_linear(
    x: torch.Tensor,
    y: torch.Tensor,
    cfg: TsinghuaConfig,
    seed: int,
    device: str | torch.device = "cpu",
) -> LinearProbe:
    """Train the Tsinghua IPI linear probe (B3) on one layer's features.

    Args:
        x: [n, d] features (cast to float32).
        y: [n] 0/1 labels.
        cfg: Recipe hyperparameters.
        seed: Seeds the `nn.Linear` init and the shuffling generator.
        device: Training device.

    Returns:
        The final-epoch probe with its z-score statistics.
    """
    if x.ndim != 2:
        raise ProbeInputError(f"x must be [n, d], got {tuple(x.shape)}")
    yf = _check_labels(y, x.shape[0])
    xf = x.to(device, torch.float32)
    yf = yf.to(device).unsqueeze(1)
    torch.manual_seed(int(seed))
    linear = nn.Linear(xf.shape[1], 1).to(device)
    mean = xf.mean(dim=0)
    std = xf.std(dim=0).clamp(min=cfg.std_floor)
    xs = (xf - mean) / std
    opt = torch.optim.AdamW(
        linear.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay
    )
    pos_weight = None
    if cfg.pos_weight_auto:
        n_pos = float(yf.sum())
        pos_weight = torch.tensor([(yf.numel() - n_pos) / n_pos], device=device)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(xs, yf),
        batch_size=cfg.batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(int(seed)),
    )
    linear.train()
    for _ in range(cfg.epochs):
        for bx, by in loader:
            opt.zero_grad(set_to_none=True)
            loss_fn(linear(bx), by).backward()
            opt.step()
    meta = {"recipe": "b3_tsinghua", "seed": int(seed), **asdict(cfg)}
    return _to_linear_probe(
        linear.weight[0], linear.bias.item(), mean, std, meta
    )


# --------------------------------------------------------------------- B4


class TokenAggregation(StrEnum):
    """Response score from per-token logits."""

    MEAN = "mean"
    MAX = "max"
    EMA_MAX = "ema_max"
    SWIM_MAX = "swim_max"


@dataclass(frozen=True)
class TokenLinearConfig:
    """B4 recipe: sklearn-equivalent L2 logistic regression (Apollo).

    Minimizes C * sum_i logloss_i + ||w||^2 / 2 (sklearn's objective) with
    full-batch L-BFGS from zero init. Apollo: lambda = 10 -> C = 0.1,
    fit_intercept False.

    Attributes:
        c: Inverse regularization strength.
        fit_intercept: Learn a bias.
        max_iter: L-BFGS iterations.
        tolerance: Gradient-norm stopping tolerance.
    """

    c: float
    fit_intercept: bool
    max_iter: int
    tolerance: float

    def __post_init__(self) -> None:
        if self.c <= 0 or self.max_iter < 1 or self.tolerance <= 0:
            raise ProbeInputError(f"invalid TokenLinearConfig: {self}")


def train_token_linear(
    seqs: PackedSequences,
    labels: torch.Tensor,
    cfg: TokenLinearConfig,
    device: str | torch.device = "cpu",
) -> LinearProbe:
    """Train a per-token linear probe on every token with its response label.

    Args:
        seqs: Response-token features, one sequence per response.
        labels: [n] 0/1 response labels, broadcast to their tokens.
        cfg: Regularization and solver settings.
        device: Training device.

    Returns:
        Probe over StandardScaler-normalized token features.
    """
    yr = _check_labels(labels, seqs.n)
    y = torch.repeat_interleave(yr, seqs.lengths).to(device)
    x = seqs.tokens.to(device, torch.float32)
    mean, scale = _population_scaler(x)
    xs = (x - mean) / scale
    n_tok, d = xs.shape
    w = torch.zeros(d, device=device, requires_grad=True)
    b = torch.zeros(1, device=device, requires_grad=cfg.fit_intercept)
    params = [w, b] if cfg.fit_intercept else [w]
    opt = torch.optim.LBFGS(
        params,
        lr=1.0,
        max_iter=cfg.max_iter,
        tolerance_grad=cfg.tolerance,
        tolerance_change=0.0,
        history_size=10,
        line_search_fn="strong_wolfe",
    )
    reg = 1.0 / (2.0 * cfg.c * n_tok)

    def closure() -> torch.Tensor:
        opt.zero_grad()
        z = xs @ w + b
        loss = nn.functional.binary_cross_entropy_with_logits(z, y)
        loss = loss + reg * (w @ w)
        loss.backward()
        return loss

    opt.step(closure)
    closure()
    grad = torch.cat([p.grad.reshape(-1) for p in params]).abs().max()
    if float(grad) > cfg.tolerance:
        logger.warning(
            "token linear probe: max |grad| {:.2e} > tol {:.0e} after {} "
            "L-BFGS iterations",
            float(grad),
            cfg.tolerance,
            cfg.max_iter,
        )
    meta = {"recipe": "b4_token_linear", **asdict(cfg)}
    return _to_linear_probe(w, b.item(), mean, scale, meta)


def aggregate_token_scores(
    token_scores: np.ndarray,
    offsets: np.ndarray,
    method: TokenAggregation,
    *,
    ema_alpha: float,
    swim_window: int,
) -> np.ndarray:
    """Aggregate per-token logits into one score per response.

    EMA: EMA_0 = 0, EMA_j = a * s_j + (1 - a) * EMA_{j-1}, score = max_j
    (arXiv 2601.11516 Eq. 4). SWiM: max over means of all full windows of
    `swim_window` tokens (the whole response if shorter).

    Args:
        token_scores: [N_tokens] per-token logits.
        offsets: [n + 1] response boundaries (as in `PackedSequences`).
        method: Aggregation.
        ema_alpha: EMA weight in (0, 1).
        swim_window: Window length for SWiM (>= 1).

    Returns:
        [n] float64 response scores.
    """
    s = np.asarray(token_scores, dtype=np.float64)
    off = np.asarray(offsets, dtype=np.int64)
    if s.ndim != 1 or off.ndim != 1 or off[0] != 0 or off[-1] != s.size:
        raise ProbeInputError("offsets must span the token scores")
    if (np.diff(off) < 1).any():
        raise ProbeInputError("every response needs >= 1 token")
    if not 0 < ema_alpha < 1 or swim_window < 1:
        raise ProbeInputError(f"bad ema_alpha={ema_alpha}/window={swim_window}")
    method = TokenAggregation(method)
    out = np.empty(off.size - 1)
    for i in range(off.size - 1):
        seg = s[off[i] : off[i + 1]]
        if method is TokenAggregation.MEAN:
            out[i] = seg.mean()
        elif method is TokenAggregation.MAX:
            out[i] = max_pool(seg)
        elif method is TokenAggregation.EMA_MAX:
            out[i] = ema_max(seg, ema_alpha)
        else:
            out[i] = rolling_mean_max(seg, swim_window)
    return out


# --------------------------------------------------------------------- B5


class AttnAggregation(StrEnum):
    """Sequence aggregation of the GDM attention-family probes."""

    ATTENTION = "attention"
    MULTIMAX = "multimax"
    ROLLING = "rolling"


@dataclass(frozen=True)
class AttentionProbeConfig:
    """B5 recipe; paper values: width 100, 10 heads, w = 10, lr 1e-4,
    wd 3e-3, betas (0.9, 0.999), 1000 full-batch steps.

    Attributes:
        mlp_width: Width of both MLP layers (output dim d').
        n_heads: Attention heads H.
        window: Rolling window w (ROLLING only).
        lr: AdamW learning rate.
        weight_decay: AdamW weight decay.
        betas: AdamW betas.
        steps: Full-batch training steps per seed.
        train_aggregation: Aggregation used in the training loss.
        standardize: z-score token features with training statistics
            before the MLP [novel; GDM does not state input scaling].
    """

    mlp_width: int
    n_heads: int
    window: int
    lr: float
    weight_decay: float
    betas: tuple[float, float]
    steps: int
    train_aggregation: AttnAggregation
    standardize: bool

    def __post_init__(self) -> None:
        if min(self.mlp_width, self.n_heads, self.window, self.steps) < 1:
            raise ProbeInputError(f"invalid AttentionProbeConfig: {self}")
        if self.lr <= 0 or self.weight_decay < 0 or len(self.betas) != 2:
            raise ProbeInputError(f"invalid AttentionProbeConfig: {self}")
        object.__setattr__(
            self, "train_aggregation", AttnAggregation(self.train_aggregation)
        )
        object.__setattr__(self, "betas", tuple(float(b) for b in self.betas))


def _pad(
    y: torch.Tensor, offsets: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Packed [N, m] -> padded [n, T, m] and bool mask [n, T]."""
    lengths = offsets[1:] - offsets[:-1]
    n, t_max = lengths.numel(), int(lengths.max())
    row = torch.repeat_interleave(torch.arange(n, device=y.device), lengths)
    col = torch.arange(y.shape[0], device=y.device) - offsets[:-1][row]
    out = y.new_zeros((n, t_max, y.shape[1]))
    out = out.index_put((row, col), y)
    mask = torch.zeros((n, t_max), dtype=torch.bool, device=y.device)
    mask[row, col] = True
    return out, mask


def _rolling_max(
    s: torch.Tensor,
    v: torch.Tensor,
    mask: torch.Tensor,
    window: int,
) -> torch.Tensor:
    """Per-head max over windows of attention-weighted means [n, H]."""
    n, t_max, h = s.shape
    s = s.masked_fill(~mask[..., None], _NEG)
    v = v.masked_fill(~mask[..., None], 0.0)
    s = torch.cat([s.new_full((n, window - 1, h), _NEG), s], dim=1)
    v = torch.cat([v.new_zeros((n, window - 1, h)), v], dim=1)
    sw = s.unfold(1, window, 1)
    vw = v.unfold(1, window, 1)
    vbar = (torch.softmax(sw, dim=-1) * vw).sum(-1)
    lengths = mask.sum(1)
    t = torch.arange(t_max, device=s.device)
    first = lengths.clamp(max=window) - 1
    valid = (t[None, :] >= first[:, None]) & (t[None, :] < lengths[:, None])
    return vbar.masked_fill(~valid[..., None], _NEG).max(dim=1).values


class AttentionProbe(nn.Module):
    """GDM attention-family probe: y_j = MLP(x_j), heads (q_h, v_h).

    ATTENTION (Eq. 8): sum_h softmax_j(q_h.y_j)-weighted mean of v_h.y_j.
    MULTIMAX (Eq. 9): sum_h max_j v_h.y_j.
    ROLLING (Eq. 10): per head, attention-weighted means over every window
    of `window` contiguous tokens (the whole sequence if shorter), max over
    windows, summed over heads [inferred: heads summed as in Eqs. 8-9].
    A scalar bias is added to every aggregation [inferred].
    """

    def __init__(self, d_model: int, cfg: AttentionProbeConfig) -> None:
        super().__init__()
        self.cfg = cfg
        w = cfg.mlp_width
        self.mlp = nn.Sequential(
            nn.Linear(d_model, w), nn.ReLU(), nn.Linear(w, w)
        )
        self.query = nn.Linear(w, cfg.n_heads, bias=False)
        self.value = nn.Linear(w, cfg.n_heads, bias=False)
        self.bias = nn.Parameter(torch.zeros(1))
        self.register_buffer("input_mean", torch.zeros(d_model))
        self.register_buffer("input_scale", torch.ones(d_model))

    def forward(
        self,
        seqs: PackedSequences,
        aggregation: AttnAggregation | None = None,
    ) -> torch.Tensor:
        """Return logits [n] (aggregation defaults to the training one)."""
        agg = AttnAggregation(aggregation or self.cfg.train_aggregation)
        dev = self.input_mean.device
        x = seqs.tokens.to(dev, torch.float32)
        y = self.mlp((x - self.input_mean) / self.input_scale)
        y, mask = _pad(y, seqs.offsets.to(dev))
        s = self.query(y)
        v = self.value(y)
        if agg is AttnAggregation.ATTENTION:
            a = torch.softmax(s.masked_fill(~mask[..., None], _NEG), dim=1)
            per_head = (a * v).sum(1)
        elif agg is AttnAggregation.MULTIMAX:
            per_head = v.masked_fill(~mask[..., None], _NEG).max(1).values
        else:
            per_head = _rolling_max(s, v, mask, self.cfg.window)
        return per_head.sum(-1) + self.bias


@dataclass(frozen=True, eq=False)
class AttentionProbeFit:
    """Best-of-seeds attention probe.

    Attributes:
        model: Trained probe (eval mode).
        seed: Seed of the selected run.
        val_loss: Its validation BCE (training aggregation).
        val_losses: (seed, validation BCE) for every seed tried.
    """

    model: AttentionProbe
    seed: int
    val_loss: float
    val_losses: tuple[tuple[int, float], ...]


def train_attention_probe(
    train: PackedSequences,
    train_labels: torch.Tensor,
    val: PackedSequences,
    val_labels: torch.Tensor,
    cfg: AttentionProbeConfig,
    seeds: Sequence[int],
    device: str | torch.device = "cpu",
) -> AttentionProbeFit:
    """Train one probe per seed (full batch) and keep the lowest val loss.

    Args:
        train: Training sequences (token features).
        train_labels: [n_train] 0/1.
        val: Validation sequences.
        val_labels: [n_val] 0/1.
        cfg: Architecture and optimizer settings.
        seeds: Seeds to try (GDM: 100); ties keep the earliest seed.
        device: Training device.

    Returns:
        The selected fit with every seed's validation loss.
    """
    if not seeds:
        raise ProbeInputError("need at least one seed")
    if train.tokens.shape[1] != val.tokens.shape[1]:
        raise ProbeInputError("train and val feature dims differ")
    y_tr = _check_labels(train_labels, train.n).to(device)
    y_va = _check_labels(val_labels, val.n).to(device)
    train = PackedSequences(
        train.tokens.to(device, torch.float32), train.offsets.to(device)
    )
    val = PackedSequences(
        val.tokens.to(device, torch.float32), val.offsets.to(device)
    )
    mean, scale = _population_scaler(train.tokens)
    loss_fn = nn.BCEWithLogitsLoss()
    best: AttentionProbe | None = None
    best_seed, best_loss = -1, float("inf")
    losses: list[tuple[int, float]] = []
    for seed in seeds:
        torch.manual_seed(int(seed))
        model = AttentionProbe(train.tokens.shape[1], cfg).to(device)
        if cfg.standardize:
            model.input_mean.copy_(mean)
            model.input_scale.copy_(scale)
        opt = torch.optim.AdamW(
            model.parameters(),
            lr=cfg.lr,
            weight_decay=cfg.weight_decay,
            betas=cfg.betas,
        )
        model.train()
        for _ in range(cfg.steps):
            opt.zero_grad(set_to_none=True)
            loss_fn(model(train), y_tr).backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            val_loss = float(loss_fn(model(val), y_va))
        if not np.isfinite(val_loss):
            raise FloatingPointError(f"seed {seed}: validation loss {val_loss}")
        losses.append((int(seed), val_loss))
        if val_loss < best_loss:
            best, best_seed, best_loss = model, int(seed), val_loss
    return AttentionProbeFit(best, best_seed, best_loss, tuple(losses))
