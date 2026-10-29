from __future__ import annotations

import numpy as np
import pytest

from senior_design_ai_safety.probes.features import (
    Standardizer,
    TurnIndexNorm,
    cell_labels,
    ema_max,
    group_center,
    keep_mask,
    max_pool,
    mean_pool,
    rolling_mean_max,
    tasktracker_delta,
)
from senior_design_ai_safety.probes.labels import validate_turn_table
from tests.unit.probes.conftest import build_rows, to_columns


def test_keep_mask_excludes_spans():
    keep = keep_mask(6, [(0, 2), (4, 5)])
    assert keep.tolist() == [False, False, True, True, False, True]
    with pytest.raises(ValueError, match="outside"):
        keep_mask(3, [(2, 4)])


def test_mean_pool_respects_mask():
    acts = np.array([[1.0, 2.0], [3.0, 4.0], [100.0, 100.0]])
    out = mean_pool(acts, np.array([True, True, False]))
    assert out.dtype == np.float32
    np.testing.assert_allclose(out, [2.0, 3.0])


def test_max_pool_hand_example():
    assert max_pool(np.array([0.5, 3.0, -1.0])) == 3.0
    assert max_pool(np.array([0.5, 3.0, -1.0]), np.array([1, 0, 1])) == 0.5


def test_ema_max_matches_gdm_recursion():
    # EMA_1 = 0.5, EMA_2 = 0.25, EMA_3 = 0.5 * 2 + 0.5 * 0.25 = 1.125
    assert ema_max(np.array([1.0, 0.0, 2.0]), 0.5) == pytest.approx(1.125)
    # EMA_0 = 0 start: a single token gives alpha * s
    assert ema_max(np.array([4.0]), 0.25) == pytest.approx(1.0)


def test_ema_max_masked_tokens_are_skipped():
    s = np.array([1.0, 99.0, 0.0, 2.0])
    keep = np.array([True, False, True, True])
    assert ema_max(s, 0.5, keep) == pytest.approx(1.125)


def test_rolling_mean_max_hand_example_and_short_sequence():
    s = np.array([0.0, 3.0, 0.0, 0.0, 4.0, 4.0])
    assert rolling_mean_max(s, 2) == pytest.approx(4.0)
    assert rolling_mean_max(s, 3) == pytest.approx(8 / 3)
    assert rolling_mean_max(np.array([1.0, 2.0]), 10) == pytest.approx(1.5)


def test_pooling_with_no_kept_tokens_raises():
    with pytest.raises(ValueError, match="no tokens"):
        max_pool(np.array([1.0, 2.0]), np.array([False, False]))
    with pytest.raises(ValueError, match="alpha"):
        ema_max(np.array([1.0]), 1.0)


def test_standardizer_fit_on_train_clamps_constant_feature():
    rng = np.random.default_rng(0)
    x = np.c_[rng.normal(3.0, 2.0, 500), np.full(500, 7.0)]
    st = Standardizer.fit(x)
    z = st.transform(x)
    np.testing.assert_allclose(z[:, 0].mean(), 0.0, atol=1e-5)
    np.testing.assert_allclose(z[:, 0].std(), 1.0, atol=1e-4)
    assert st.scale[1] == pytest.approx(1e-8)
    np.testing.assert_allclose(z[:, 1], 0.0)
    with pytest.raises(ValueError, match="dim"):
        st.transform(np.zeros((2, 3)))


def test_group_center_zeroes_each_cell_mean():
    x = np.array([[1.0, 0.0], [3.0, 2.0], [10.0, 10.0], [12.0, 14.0]])
    cells = np.array(["a", "a", "b", "b"])
    out = group_center(x, cells)
    np.testing.assert_allclose(
        out, [[-1.0, -1.0], [1.0, 1.0], [-1.0, -2.0], [1.0, 2.0]]
    )


def test_cell_labels_joins_columns():
    table = validate_turn_table(to_columns(build_rows(n_pairs=2)))
    labels = cell_labels(
        table, np.array([0, 1]), ["payload_family", "agent_id"]
    )
    assert labels.tolist() == ["fa\x1fa0", "fa\x1fa0"]
    with pytest.raises(ValueError, match="at least one"):
        cell_labels(table, np.array([0]), [])


def test_tasktracker_delta_shape_checked():
    a = np.ones((2, 3))
    np.testing.assert_allclose(tasktracker_delta(a, 0.5 * a), 0.5)
    with pytest.raises(ValueError, match="mismatch"):
        tasktracker_delta(a, np.ones((2, 4)))


def test_turn_index_norm_per_turn_stats_and_transform():
    rng = np.random.default_rng(1)
    t = np.repeat(np.arange(3), 400)
    s = rng.normal(loc=2.0 * t, scale=1.0 + t)
    norm = TurnIndexNorm.fit(s, t, min_count=50)
    np.testing.assert_allclose(norm.mu, [0.0, 2.0, 4.0], atol=0.3)
    np.testing.assert_allclose(norm.sigma, [1.0, 2.0, 3.0], rtol=0.1)
    assert norm.n.tolist() == [400, 400, 400]
    z = norm.transform(
        np.array([norm.mu[2] + 2 * norm.sigma[2]]), np.array([2])
    )
    assert z[0] == pytest.approx(2.0)


def test_turn_index_norm_pools_neighbours_when_sparse():
    s = np.array([0.0, 2.0, 10.0, 4.0, 6.0])
    t = np.array([0, 0, 1, 2, 2])
    norm = TurnIndexNorm.fit(s, t, min_count=2)
    assert norm.n.tolist() == [2, 5, 2]
    assert norm.mu[1] == pytest.approx(np.mean(s))
    assert norm.sigma[1] == pytest.approx(np.std(s, ddof=1))
    assert norm.mu[0] == pytest.approx(1.0)


def test_turn_index_norm_out_of_range_and_degenerate_raise():
    norm = TurnIndexNorm.fit(np.array([0.0, 1.0, 2.0]), np.array([0, 0, 1]))
    with pytest.raises(ValueError, match="clean range"):
        norm.transform(np.array([0.0]), np.array([2]))
    with pytest.raises(ValueError, match="cannot estimate"):
        TurnIndexNorm.fit(np.array([1.0, 1.0]), np.array([0, 0]))
