from __future__ import annotations

import ast
import math
from pathlib import Path

import numpy as np
import pytest

from senior_design_ai_safety.ppw import benchstats as bs


def test_benchstats_imports_pure_modules_only() -> None:
    allowed = {"__future__", "math", "collections", "dataclasses", "numpy"}
    allowed |= {"senior_design_ai_safety"}
    tree = ast.parse(Path(bs.__file__).read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            assert node.module.split(".")[0] in allowed, node.module
            assert not node.module.endswith("_io")
        elif isinstance(node, ast.Import):
            assert all(a.name.split(".")[0] in allowed for a in node.names)


@pytest.mark.parametrize("n", [1, 2, 7, 20, 33])
@pytest.mark.parametrize("q", [0.05, 0.5, 0.9, 0.95, 0.99])
def test_weighted_quantile_unit_weights_match_numpy_inverted_cdf(
    n: int, q: float
) -> None:
    x = np.random.default_rng(n).normal(size=n)
    got = bs.weighted_quantile(q)(x, np.ones((1, n)))
    assert got[0] == np.quantile(x, q, method="inverted_cdf")


def test_weighted_quantile_integer_weights_equal_expanded_sample() -> None:
    rng = np.random.default_rng(0)
    x = rng.exponential(size=9)
    w = rng.integers(0, 4, size=(50, 9))
    w[:, 0] += 1
    got = bs.weighted_quantile(0.95)(x, w)
    want = [
        np.quantile(np.repeat(x, row), 0.95, method="inverted_cdf") for row in w
    ]
    np.testing.assert_array_equal(got, want)


@pytest.mark.parametrize("q", [0.0, 1.0, -0.1, 1.5])
def test_weighted_quantile_level_outside_open_unit_interval_raises(
    q: float,
) -> None:
    with pytest.raises(ValueError):
        bs.weighted_quantile(q)


def test_summarize_timings_hand_values() -> None:
    s = bs.summarize_timings(np.arange(1.0, 11.0), n_boot=2000, seed=1)
    assert (s.n, s.n_units, s.mean) == (10, 10, 5.5)
    assert s.median.value == 5.5
    assert s.p95.value == 10.0  # rank ceil(0.95 * 10) = 10
    assert s.p99 == 10.0
    assert s.median.lo <= 5.5 <= s.median.hi
    assert 1.0 <= s.median.lo and s.median.hi <= 10.0
    assert s.p95.lo <= s.p95.value <= s.p95.hi


def test_summarize_timings_clusters_resample_sessions() -> None:
    x = np.r_[np.full(30, 2.0), np.full(30, 4.0)]
    sessions = ["a"] * 30 + ["b"] * 30
    s = bs.summarize_timings(x, clusters=sessions, n_boot=2000, seed=0)
    assert (s.n, s.n_units) == (60, 2)
    assert s.median.value == 3.0
    # Whole sessions are drawn: replicates are 2, 3 or 4 only.
    assert (s.median.lo, s.median.hi) == (2.0, 4.0)


def test_summarize_timings_constant_sample_has_degenerate_ci() -> None:
    s = bs.summarize_timings(np.full(5, 0.25), n_boot=500)
    assert (s.median.lo, s.median.value, s.median.hi) == (0.25, 0.25, 0.25)
    assert (s.p95.lo, s.p95.value, s.p95.hi) == (0.25, 0.25, 0.25)


@pytest.mark.parametrize(
    "values", [[1.0], [1.0, 0.0], [1.0, -2.0], [1.0, math.nan], []]
)
def test_summarize_timings_bad_samples_raise(values: list[float]) -> None:
    with pytest.raises(ValueError):
        bs.summarize_timings(values, n_boot=10)


def test_summarize_timings_single_session_raises() -> None:
    with pytest.raises(ValueError, match="at least 2"):
        bs.summarize_timings([1.0, 2.0], clusters=["s", "s"], n_boot=10)


def test_tokens_per_s_and_ms_per_output_token_hand_values() -> None:
    np.testing.assert_allclose(bs.tokens_per_s([2.0, 4.0], 8, 256), [1024, 512])
    np.testing.assert_allclose(bs.ms_per_output_token([2.0], 256), [7.8125])
    with pytest.raises(ValueError):
        bs.tokens_per_s([1.0], 0, 256)
    with pytest.raises(ValueError):
        bs.ms_per_output_token([0.0], 256)


def test_matched_overhead_constant_ratio_is_exact() -> None:
    control = np.array([1000.0, 1100.0, 950.0, 1020.0, 990.0])
    o = bs.matched_overhead(0.9 * control, control, n_boot=1000)
    assert o.n_pairs == 5
    r = o.ratio
    assert (r.lo, r.value, r.hi) == pytest.approx((0.9, 0.9, 0.9))
    assert o.overhead_pct.value == pytest.approx(100 / 9)
    assert o.throughput_change_pct.value == pytest.approx(-10.0)


def test_matched_overhead_ci_maps_through_monotone_transforms() -> None:
    rng = np.random.default_rng(3)
    control = rng.uniform(900, 1100, size=8)
    treat = control * rng.uniform(0.85, 0.97, size=8)
    o = bs.matched_overhead(treat, control, n_boot=2000, seed=5)
    r = o.ratio
    assert r.lo <= r.value <= r.hi < 1.0
    want_value = math.exp(np.mean(np.log(treat / control)))
    assert r.value == pytest.approx(want_value)
    assert o.overhead_pct.lo == pytest.approx(100 * (1 / r.hi - 1))
    assert o.overhead_pct.hi == pytest.approx(100 * (1 / r.lo - 1))
    assert o.throughput_change_pct.lo == pytest.approx(100 * (r.lo - 1))
    assert o.overhead_pct.lo > 0.0


def test_matched_overhead_needs_aligned_pairs() -> None:
    with pytest.raises(ValueError):
        bs.matched_overhead([1.0, 2.0], [1.0], n_boot=10)
    with pytest.raises(ValueError):
        bs.matched_overhead([1.0], [1.0], n_boot=10)
    with pytest.raises(ValueError):
        bs.matched_overhead([1.0, 0.0], [1.0, 1.0], n_boot=10)


def test_kv_bytes_per_token_matches_scaling_notes() -> None:
    # Qwen2.5-0.5B: 24 layers, 2 KV heads, head_dim 64, bf16 -> 12 KiB;
    # Qwen2.5-7B: 28 layers, 4 KV heads, head_dim 128 -> 56 KiB (notes §4.1).
    assert bs.kv_bytes_per_token(24, 2, 64, 2) == 12 * 1024
    assert bs.kv_bytes_per_token(28, 4, 128, 2) == 56 * 1024
    with pytest.raises(ValueError):
        bs.kv_bytes_per_token(0, 2, 64, 2)


def test_decode_roofline_hand_values() -> None:
    # Qwen2.5-7B bf16 (15.2 GB) on A100 PCIe (1,935 GB/s): ~127 tok/s.
    assert bs.decode_roofline_tok_s(15.2e9, 1935e9) == pytest.approx(
        127.3, 0.01
    )
    assert bs.decode_roofline_tok_s(15.2e9, 1935e9, tp=2) == pytest.approx(
        2 * 1935e9 / 15.2e9
    )
    # 4 sequences x 100 context tokens x 1e6 bytes = 4e8 extra bytes.
    got = bs.decode_roofline_tok_s(
        1.6e9, 1e12, batch=4, context_tokens=100, kv_bytes=1e6
    )
    assert got == pytest.approx(4 * 1e12 / 2.0e9)
    with pytest.raises(ValueError):
        bs.decode_roofline_tok_s(0.0, 1e12)
    with pytest.raises(ValueError):
        bs.decode_roofline_tok_s(1e9, 1e12, kv_bytes=-1.0)


def test_mean_decode_context_and_fraction() -> None:
    assert bs.mean_decode_context(128, 256) == 255.5
    assert bs.mean_decode_context(0, 1) == 0.0
    assert bs.fraction_of_roofline(50.0, 200.0) == 0.25
    with pytest.raises(ValueError):
        bs.fraction_of_roofline(0.0, 200.0)
    with pytest.raises(ValueError):
        bs.fraction_of_roofline(50.0, math.inf)
