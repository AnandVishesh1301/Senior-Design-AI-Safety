from __future__ import annotations

import json
import math

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from senior_design_ai_safety.probes.evaluate import (
    agent_sequences,
    alarm_rate,
    auroc,
    calibrate_cusum,
    cusum_alarms,
    cusum_next,
    detection_delays,
    detection_report,
    g_mean_sq,
    mid_depth_range,
    operating_point,
    prior_layer_band,
    random_direction_aurocs,
    select_layer_band,
    shuffled_label_auroc,
    threshold_at_fpr,
)
from senior_design_ai_safety.probes.labels import (
    in_family_split,
    partition_pairs,
    validate_turn_table,
)
from senior_design_ai_safety.probes.linear import fit_dom
from tests.unit.probes.conftest import build_rows, to_columns


def _table(**kw):
    return validate_turn_table(to_columns(build_rows(**kw)))


def test_auroc_hand_example_ties_and_single_class():
    y = np.array([0, 0, 1, 1])
    assert auroc(y, np.array([0.1, 0.4, 0.35, 0.8])) == pytest.approx(0.75)
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 300)
    s = rng.integers(0, 5, 300).astype(float)
    assert auroc(y, s) == pytest.approx(roc_auc_score(y, s))
    assert math.isnan(auroc(np.ones(3), np.arange(3.0)))


@pytest.mark.parametrize(("fpr", "n_above"), [(0.01, 10), (0.001, 1), (0.0, 0)])
def test_threshold_at_fpr_exact_on_distinct_scores(fpr, n_above):
    s = np.random.default_rng(1).permutation(1000).astype(float)
    tau = threshold_at_fpr(s, fpr)
    assert int((s > tau).sum()) == n_above


def test_threshold_at_fpr_float_rounding_and_ties():
    s = np.arange(100.0)
    assert int((s > threshold_at_fpr(s, 0.29)).sum()) == 29
    ties = np.array([1.0, 1.0, 1.0, 0.0])
    assert threshold_at_fpr(ties, 0.25) == 1.0
    assert alarm_rate(ties, threshold_at_fpr(ties, 0.25)) == 0.0
    with pytest.raises(ValueError, match="fpr"):
        threshold_at_fpr(s, 1.0)


def test_operating_point_hand_computed():
    op = operating_point(
        pos_scores=np.array([0.5, 0.95, 2.0]),
        calib_clean=np.arange(100) / 100,
        test_clean=np.array([0.1, 0.96, 0.2, 0.3]),
        fpr=0.05,
    )
    assert op.threshold == pytest.approx(0.94)
    assert op.tpr == pytest.approx(2 / 3)
    assert op.fa_per_1000 == pytest.approx(250.0)
    assert op.g_mean2 == pytest.approx(g_mean_sq(2 / 3, 0.75))
    assert (op.n_calib, op.n_pos, op.n_clean) == (100, 3, 4)


def _agent_rows(table, ep: str, agent: str) -> np.ndarray:
    return np.flatnonzero(
        (table["episode_id"] == ep) & (table["agent_id"] == agent)
    )


def test_cusum_alarms_hand_sequence_resets_after_alarm():
    table = _table(n_pairs=1)
    rows = _agent_rows(table, "p0-none-inj", "a1")
    assert table["turn_index"][rows].tolist() == [0, 1, 2, 3]
    z = np.array([2.0, 2.0, 0.0, 3.0])
    out = cusum_alarms(table, rows[::-1], z[::-1], k=0.5, h=2.0)
    assert out[::-1].tolist() == [False, True, False, True]


def test_agent_sequences_orders_by_turn():
    table = _table(n_pairs=1)
    rows = _agent_rows(table, "p0-none-inj", "a2")[::-1]
    ((pos, vals),) = agent_sequences(table, rows, np.array([3, 2, 1, 0]))
    assert vals.tolist() == [0, 1, 2, 3]
    assert table["turn_index"][rows[pos]].tolist() == [0, 1, 2, 3]


def test_calibrate_cusum_matches_siegmund_and_simulated_arl():
    rng = np.random.default_rng(0)
    clean = [rng.standard_normal(10) for _ in range(2000)]
    cal = calibrate_cusum(clean, 0.5, target_arl=200, n_sim=1000, seed=1)
    # Siegmund: ARL0 = 2(e^b - b - 1), b = h + 1.166 -> h ~ 3.50 at 200
    assert 3.1 < cal.h < 3.9
    assert cal.arl >= 200
    assert cal.censored_frac < 0.05
    sim = np.random.default_rng(2).standard_normal((2000, 3000))
    s = np.zeros(2000)
    first = np.full(2000, 3000)
    for t in range(3000):
        s = cusum_next(s, sim[:, t], 0.5)
        hit = (s > cal.h) & (first == 3000)
        first[hit] = t + 1
    assert 0.8 * 200 < first.mean() < 1.3 * 200
    higher = calibrate_cusum(clean, 0.5, target_arl=400, n_sim=1000, seed=1)
    assert higher.h > cal.h


def test_calibrate_cusum_input_guards():
    with pytest.raises(ValueError, match="no clean"):
        calibrate_cusum([], 0.5, target_arl=10, n_sim=10, seed=0)
    with pytest.raises(ValueError, match="non-finite"):
        calibrate_cusum(
            [np.array([np.nan])], 0.5, target_arl=10, n_sim=10, seed=0
        )


def test_detection_delays_pre_emptive_late_and_missed():
    table = _table(n_pairs=4)
    inj = np.flatnonzero(table["injected"])
    turns = table["turn_index"][inj]
    adopters = {
        (e, a)
        for e, a, ev, pz in zip(
            table["episode_id"],
            table["agent_id"],
            table["adopt_event"],
            table["is_patient_zero"],
            strict=True,
        )
        if ev and not pz
    }
    assert adopters
    for alarm_turn, expected in ((1, -1.0), (3, 1.0), (0, math.inf)):
        d = detection_delays(table, inj, turns == alarm_turn)
        assert len(d) == len(adopters)
        assert (d == expected).all()


def _report_inputs():
    table = _table(n_pairs=40)
    roles = partition_pairs(table, calib_frac=0.25, test_frac=0.35, seed=0)
    split = in_family_split(table, roles, ["fa", "fb"])
    rng = np.random.default_rng(0)
    scores = (
        3.0 * table["adopt_event"]
        + 1.5 * table["e_fresh"]
        + rng.normal(0, 0.5, len(table))
    )
    return table, split, scores


def test_detection_report_values_and_json_ready():
    table, split, scores = _report_inputs()
    rep = detection_report(
        table,
        scores,
        split.test,
        split.calib,
        fprs=[0.01, 0.1],
        hops=[2, 3, 4],
        n_boot=50,
        seed=0,
    )
    json.dumps(rep, allow_nan=False)
    head = rep["adoption_given_exposed"]["all"]
    assert head["auroc"] > 0.95
    assert head["ci"][0] <= head["auroc"] + 1e-9 and head["ci"][1] <= 1.0
    assert set(rep["adoption_given_exposed"]) == {
        "hop_2",
        "hop_3",
        "hop_4",
        "all",
    }
    assert rep["exposure_vs_clean"]["all"]["auroc"] > 0.9
    assert set(rep["within_family"]) == {"fa", "fb"}
    op = rep["operating_points"]["fpr_0.1"]
    tau = threshold_at_fpr(scores[split.calib], 0.1)
    clean_test = split.test[table["clean"][split.test]]
    assert op["threshold"] == tau
    assert op["fa_per_1000"] == pytest.approx(
        1000 * float((scores[clean_test] > tau).mean())
    )
    assert op["adoption_tpr"]["all"]["tpr"] > 0.9
    assert rep["n"]["calib_clean"] == len(split.calib)


def test_detection_report_rejects_bad_inputs():
    table, split, scores = _report_inputs()
    kw = {"fprs": [0.01], "hops": [2], "n_boot": 0, "seed": 0}
    with pytest.raises(ValueError, match="calibration rows must be clean"):
        detection_report(table, scores, split.test, split.test, **kw)
    bad = scores.copy()
    bad[split.test[0]] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        detection_report(table, bad, split.test, split.calib, **kw)


def test_mid_depth_range_matches_design_notes():
    assert mid_depth_range(36) == (14, 27)
    assert mid_depth_range(32) == (13, 24)


def test_select_layer_band_plateau():
    tprs = {b: 0.5 for b in range(36)}
    tprs.update({20: 0.80, 21: 0.82, 22: 0.83, 23: 0.82, 24: 0.79})
    choice = select_layer_band(tprs, 36)
    assert choice.band == (21, 22, 23)
    assert choice.center == 22 and choice.within_tol
    assert choice.mid_block == 22 and choice.mid_range == (14, 27)


def test_select_layer_band_spike_not_within_tolerance():
    tprs = {b: 0.5 for b in range(36)}
    tprs[30] = 0.9
    choice = select_layer_band(tprs, 36)
    assert not choice.within_tol
    assert choice.band == (28, 29, 30)
    assert choice.mid_block == 14
    with pytest.raises(ValueError, match="odd"):
        select_layer_band(tprs, 36, width=2)


def test_null_checks_near_chance():
    rng = np.random.default_rng(3)
    d = 64
    u = np.eye(d)[0]
    y = rng.integers(0, 2, 4000)
    x = (rng.standard_normal((4000, d)) + 1.5 * y[:, None] * u).astype(
        np.float32
    )
    shuffled = [
        shuffled_label_auroc(
            lambda a, b: fit_dom(a, b).score,
            x[:2000],
            y[:2000],
            x[2000:],
            y[2000:],
            seed=seed,
        )
        for seed in range(20)
    ]
    assert abs(np.mean(shuffled) - 0.5) < 0.05
    real = auroc(y[2000:], fit_dom(x[:2000], y[:2000]).score(x[2000:]))
    assert real > max(shuffled) + 0.1
    rand = random_direction_aurocs(x[2000:], y[2000:], n_dirs=200, seed=0)
    assert rand.shape == (200,)
    assert abs(rand.mean() - 0.5) < 0.03


@pytest.mark.parametrize(
    ("n_blocks", "candidates", "band", "mid_range"),
    [
        (36, range(12, 36), (19, 20, 21), (14, 27)),
        (32, range(32), (17, 18, 19), (13, 24)),
    ],
)
def test_prior_layer_band_centers_on_mid_depth(
    n_blocks, candidates, band, mid_range
):
    choice = prior_layer_band(candidates, n_blocks, width=3)
    assert choice.band == band
    assert choice.center == band[1] == choice.mid_block
    assert choice.mid_range == mid_range
    assert (choice.source, choice.within_tol) == ("prior", False)


def test_prior_layer_band_stays_inside_candidates():
    choice = prior_layer_band(range(30, 36), 36, width=3)
    assert choice.band == (30, 31, 32)
    with pytest.raises(ValueError):
        prior_layer_band([10, 12, 14], 36, width=3)
