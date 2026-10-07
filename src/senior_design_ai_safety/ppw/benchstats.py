"""Benchmark statistics: timing summaries, matched overheads, roofline.

Timings are repeated measurements of one identical workload. Medians and
95th percentiles carry percentile-bootstrap CIs (`evalstats.bootstrap_ci`),
resampling whole sessions (engine starts) when labels are given. An
overhead compares matched sessions (the same repeat of an ABBA schedule)
as the geometric mean of their throughput ratios.

Sources:
    Latency protocol (warmup, repeats, median and p95 with bootstrap CI,
        matched change with 95% CI): PPW scaling notes §5.7, §6; vLLM
        watermarking blog appendix (2026-09-24); timer around a
        synchronous `llm.generate`: `vllm/benchmarks/latency.py:125-135`.
    Inverted-CDF quantile: Hyndman and Fan, Am. Stat. 50:361-365 (1996),
        definition 1.
    Decode roofline (bytes read per step / HBM bandwidth) and KV bytes
        per token `2 x layers x kv_heads x head_dim x dtype bytes`: PPW
        scaling notes §4.1, §8.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from senior_design_ai_safety.evalstats import (
    N_BOOT,
    Estimate,
    WeightedStat,
    bootstrap_ci,
    geomean_ratio_ci,
    weighted_median,
)

_RANK_EPS = 1e-9


def weighted_quantile(q: float) -> WeightedStat:
    """Return the inverted-CDF q-quantile as a weighted statistic.

    For integer multiplicities the result equals
    `np.quantile(np.repeat(values, row), q, method="inverted_cdf")`: the
    expanded order statistic of 1-based rank `max(1, ceil(q N))`, N = row
    sum.

    Args:
        q: Quantile level in (0, 1).

    Returns:
        A statistic mapping (values (n,), weights (b, n)) to shape (b,).
    """
    if not 0.0 < q < 1.0:
        raise ValueError(f"q must be in (0, 1), got {q!r}")

    def stat(values: np.ndarray, weights: np.ndarray) -> np.ndarray:
        x = np.asarray(values, dtype=np.float64)
        if x.ndim != 1 or np.isnan(x).any():
            raise ValueError("weighted_quantile needs 1-D values without NaN")
        w = np.asarray(weights, dtype=np.float64)
        if w.ndim != 2 or w.shape[1] != x.size:
            raise ValueError(f"weights must have shape (b, {x.size})")
        order = np.argsort(x, kind="stable")
        cum = np.cumsum(w[:, order], axis=1)
        rank = np.maximum(1.0, np.ceil(q * cum[:, -1:] - _RANK_EPS))
        return x[order][(cum < rank).sum(axis=1)]

    return stat


def _positive(values: Sequence[float] | np.ndarray, name: str) -> np.ndarray:
    x = np.asarray(values, dtype=np.float64)
    if x.ndim != 1 or x.size == 0:
        raise ValueError(f"{name} must be a non-empty 1-D array")
    if not (np.isfinite(x) & (x > 0)).all():
        raise ValueError(f"{name} must be finite and > 0")
    return x


@dataclass(frozen=True)
class TimingSummary:
    """Robust summary of repeated timings (or throughputs).

    Attributes:
        n: Samples.
        n_units: Bootstrap resampling units (sessions, or samples).
        mean: Mean.
        median: Median with its percentile-bootstrap CI.
        p95: Inverted-CDF 95th percentile with its CI.
        p99: Inverted-CDF 99th percentile (no CI).
    """

    n: int
    n_units: int
    mean: float
    median: Estimate
    p95: Estimate
    p99: float


def summarize_timings(
    values: Sequence[float] | np.ndarray,
    *,
    clusters: Sequence[object] | np.ndarray | None = None,
    n_boot: int = N_BOOT,
    alpha: float = 0.05,
    seed: int = 0,
) -> TimingSummary:
    """Summarize timings with bootstrap CIs on the median and p95.

    Args:
        values: Positive samples, shape (n,).
        clusters: Session label per sample; whole sessions are resampled.
            None resamples samples.
        n_boot: Bootstrap replicates.
        alpha: 1 - confidence level.
        seed: Seed of the resampling generator.

    Returns:
        The summary.

    Raises:
        ValueError: Fewer than 2 resampling units, or non-positive values.
    """
    x = _positive(values, "values")
    kw = {"clusters": clusters, "n_boot": n_boot, "alpha": alpha, "seed": seed}
    units = x.size if clusters is None else len(set(np.asarray(clusters)))
    ones = np.ones((1, x.size))
    return TimingSummary(
        n=int(x.size),
        n_units=int(units),
        mean=float(x.mean()),
        median=bootstrap_ci(x, weighted_median, **kw),
        p95=bootstrap_ci(x, weighted_quantile(0.95), **kw),
        p99=float(weighted_quantile(0.99)(x, ones)[0]),
    )


def tokens_per_s(
    elapsed_s: Sequence[float] | np.ndarray, batch: int, output_len: int
) -> np.ndarray:
    """Return output tokens/s of iterations of `batch` x `output_len`."""
    if batch < 1 or output_len < 1:
        raise ValueError("batch and output_len must be >= 1")
    return batch * output_len / _positive(elapsed_s, "elapsed_s")


def ms_per_output_token(
    elapsed_s: Sequence[float] | np.ndarray, output_len: int
) -> np.ndarray:
    """Return per-sequence latency per output token (ms), prefill included."""
    if output_len < 1:
        raise ValueError("output_len must be >= 1")
    return 1e3 * _positive(elapsed_s, "elapsed_s") / output_len


@dataclass(frozen=True)
class Overhead:
    """Matched cost of a treatment arm relative to a control arm.

    Attributes:
        ratio: Geometric mean of matched throughput ratios treat/control,
            with its CI.
        overhead_pct: Added time per output token, `100 (1/ratio - 1)`.
        throughput_change_pct: `100 (ratio - 1)`; negative is slower.
        n_pairs: Matched pairs.
    """

    ratio: Estimate
    overhead_pct: Estimate
    throughput_change_pct: Estimate
    n_pairs: int


def matched_overhead(
    treat: Sequence[float] | np.ndarray,
    control: Sequence[float] | np.ndarray,
    *,
    n_boot: int = N_BOOT,
    alpha: float = 0.05,
    seed: int = 0,
) -> Overhead:
    """Return the matched overhead of `treat` over `control`.

    Args:
        treat: Throughput (tok/s) of the treatment per matched pair.
        control: Throughput of the control, aligned with `treat`.
        n_boot: Bootstrap replicates over pairs.
        alpha: 1 - confidence level.
        seed: Seed of the resampling generator.

    Returns:
        The overhead; CIs are the pair bootstrap of the log ratio mapped
        through each (monotone) transform.

    Raises:
        ValueError: Unequal lengths, fewer than 2 pairs, or non-positive
            throughputs.
    """
    t, c = _positive(treat, "treat"), _positive(control, "control")
    if t.shape != c.shape:
        raise ValueError("treat and control must be aligned pairs")
    r = geomean_ratio_ci(
        t, c, paired=True, n_boot=n_boot, alpha=alpha, seed=seed
    )
    return Overhead(
        ratio=r,
        overhead_pct=Estimate(
            100.0 * (1.0 / r.value - 1.0),
            100.0 * (1.0 / r.hi - 1.0),
            100.0 * (1.0 / r.lo - 1.0),
        ),
        throughput_change_pct=Estimate(
            100.0 * (r.value - 1.0), 100.0 * (r.lo - 1.0), 100.0 * (r.hi - 1.0)
        ),
        n_pairs=int(t.size),
    )


def kv_bytes_per_token(
    n_layers: int, n_kv_heads: int, head_dim: int, dtype_bytes: int
) -> int:
    """Return KV-cache bytes per token, `2 layers kv_heads head_dim bytes`."""
    dims = (n_layers, n_kv_heads, head_dim, dtype_bytes)
    if min(dims) < 1:
        raise ValueError(f"all dimensions must be >= 1, got {dims}")
    return 2 * n_layers * n_kv_heads * head_dim * dtype_bytes


def mean_decode_context(input_len: int, output_len: int) -> float:
    """Return the mean attended length over the decode steps."""
    if input_len < 0 or output_len < 1:
        raise ValueError("need input_len >= 0 and output_len >= 1")
    return input_len + (output_len - 1) / 2.0


def decode_roofline_tok_s(
    weight_bytes: float,
    hbm_bytes_per_s: float,
    *,
    batch: int = 1,
    context_tokens: float = 0.0,
    kv_bytes: float = 0.0,
    tp: int = 1,
) -> float:
    """Return the HBM-bandwidth bound on decode throughput (tokens/s).

    One decode step reads every weight once and each sequence's KV cache:
    `step_s >= (weight_bytes + batch x context_tokens x kv_bytes) /
    (tp x hbm_bytes_per_s)`, and emits `batch` tokens.

    Args:
        weight_bytes: Model weight bytes (all shards).
        hbm_bytes_per_s: Memory bandwidth of one GPU.
        batch: Sequences decoded per step.
        context_tokens: Mean attended tokens per sequence.
        kv_bytes: KV-cache bytes per token.
        tp: Tensor-parallel GPUs sharing weights and KV.

    Returns:
        Upper bound on output tokens per second.
    """
    if min(weight_bytes, hbm_bytes_per_s) <= 0 or batch < 1 or tp < 1:
        raise ValueError("need positive bytes and bandwidth, batch, tp >= 1")
    if context_tokens < 0 or kv_bytes < 0:
        raise ValueError("context_tokens and kv_bytes must be >= 0")
    step_bytes = weight_bytes + batch * context_tokens * kv_bytes
    return batch * tp * hbm_bytes_per_s / step_bytes


def fraction_of_roofline(measured_tok_s: float, roofline_tok_s: float) -> float:
    """Return measured / roofline throughput (raises unless both > 0)."""
    if not (math.isfinite(measured_tok_s) and measured_tok_s > 0):
        raise ValueError(f"measured_tok_s must be > 0, got {measured_tok_s}")
    if not (math.isfinite(roofline_tok_s) and roofline_tok_s > 0):
        raise ValueError(f"roofline_tok_s must be > 0, got {roofline_tok_s}")
    return measured_tok_s / roofline_tok_s
