from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.stats import norm

from senior_design_ai_safety.probes.evaluate import auroc
from senior_design_ai_safety.probes.linear import (
    LinearProbe,
    fit_dom,
    fit_logreg,
    fit_tasktracker,
)

D = 16
SHIFT = 1.5


def _planted(n: int, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Isotropic N(0, I) with positives shifted by SHIFT along unit u."""
    rng = np.random.default_rng(seed)
    u = np.zeros(D)
    u[3] = 1.0
    y = rng.integers(0, 2, n)
    x = rng.standard_normal((n, D)) + SHIFT * y[:, None] * u
    return x.astype(np.float32), y, u


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def test_fit_dom_recovers_planted_direction_and_analytic_auroc():
    x, y, u = _planted(6000, 0)
    probe = fit_dom(x[:2000], y[:2000])
    assert _cos(probe.weight, u) > 0.97
    analytic = norm.cdf(SHIFT / math.sqrt(2))
    assert auroc(y[2000:], probe.score(x[2000:])) == pytest.approx(
        analytic, abs=0.02
    )


def test_fit_dom_group_centering_removes_cell_confound():
    rng = np.random.default_rng(1)
    u, v = np.eye(D)[0], np.eye(D)[1]
    xs, ys, cells = [], [], []
    for cell, offset, p_pos in (("a", 4.0, 0.9), ("b", -4.0, 0.1)):
        y = (rng.random(800) < p_pos).astype(int)
        x = rng.standard_normal((800, D)) + offset * v + SHIFT * y[:, None] * u
        xs.append(x)
        ys.append(y)
        cells += [cell] * 800
    x, y = np.vstack(xs), np.concatenate(ys)
    pooled = fit_dom(x, y)
    centered = fit_dom(x, y, cells=np.array(cells))
    assert _cos(centered.weight, u) > 0.95
    assert _cos(pooled.weight, u) < 0.5
    assert centered.meta["n_cells"] == 2


def test_fit_dom_offsets_by_clean_mean():
    x, y, _ = _planted(500, 2)
    clean = x[y == 0] + 10.0
    probe = fit_dom(x, y, clean_x=clean)
    np.testing.assert_allclose(probe.mean, clean.mean(axis=0), rtol=1e-5)
    np.testing.assert_allclose(probe.score(clean).mean(), 0.0, atol=1e-3)


def test_fit_dom_without_both_classes_in_any_cell_raises():
    x = np.zeros((4, D), np.float32)
    with pytest.raises(ValueError, match="both classes"):
        fit_dom(x, np.array([1, 1, 0, 0]), cells=np.array(["a", "a", "b", "b"]))


def test_fit_logreg_recovers_direction_and_round_trips():
    x, y, u = _planted(1200, 3)
    groups = np.repeat(np.arange(120), 10)
    probe = fit_logreg(
        x, y, groups, c_grid=[1e-3, 1e-2, 1.0], n_splits=3, seed=0
    )
    assert probe.kind == "logreg"
    assert probe.meta["C"] in (1e-3, 1e-2, 1.0)
    assert set(probe.meta["cv_ap_by_c"]) == {"0.001", "0.01", "1.0"}
    assert _cos(probe.weight / probe.scale, u) > 0.95
    x_test, y_test, _ = _planted(2000, 4)
    assert auroc(y_test, probe.score(x_test)) == pytest.approx(
        norm.cdf(SHIFT / math.sqrt(2)), abs=0.03
    )
    back = LinearProbe.from_dict(probe.to_dict())
    np.testing.assert_array_equal(back.score(x_test), probe.score(x_test))
    assert back.meta == probe.meta


def test_linear_probe_score_matches_standardized_formula():
    w = np.array([1.0, -2.0], np.float32)
    probe = LinearProbe(
        kind="logreg",
        weight=w,
        bias=0.5,
        mean=np.array([1.0, 1.0], np.float32),
        scale=np.array([2.0, 4.0], np.float32),
    )
    out = probe.score(np.array([[3.0, 5.0]]))
    assert out.dtype == np.float32
    assert out[0] == pytest.approx((3 - 1) / 2 * 1 + (5 - 1) / 4 * -2 + 0.5)
    with pytest.raises(ValueError, match="expected"):
        probe.score(np.zeros((1, 3)))


def test_linear_probe_from_dict_rejects_bad_input():
    good = LinearProbe(kind="dom", weight=np.ones(3, np.float32), bias=0.0)
    d = good.to_dict()
    with pytest.raises(ValueError, match="kind"):
        LinearProbe.from_dict({**d, "meta": {**d["meta"], "kind": "mlp"}})
    with pytest.raises(ValueError, match="shape"):
        LinearProbe.from_dict(
            {**d, "arrays": {**d["arrays"], "mean": np.zeros(4)}}
        )


def test_fit_tasktracker_uses_sklearn_defaults_on_raw_delta():
    x, y, u = _planted(800, 5)
    probe = fit_tasktracker(x, y)
    assert probe.kind == "tasktracker"
    assert probe.mean is None and probe.scale is None
    assert _cos(probe.weight, u) > 0.9
    x_test, y_test, _ = _planted(1000, 6)
    assert auroc(y_test, probe.score(x_test)) > 0.8


def test_fits_reject_single_class():
    x = np.zeros((4, D), np.float32)
    with pytest.raises(ValueError, match="both classes"):
        fit_tasktracker(x, np.ones(4))
