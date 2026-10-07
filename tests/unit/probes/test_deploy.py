from __future__ import annotations

import numpy as np
import pytest

from senior_design_ai_safety.mas.defenses.quarantine import ema_update
from senior_design_ai_safety.probes.deploy import (
    calibrate_gate,
    ema_path,
    fit_norm,
    gate_score,
    head_z,
    norm_from_dict,
    norm_to_dict,
)
from senior_design_ai_safety.probes.features import TurnIndexNorm
from senior_design_ai_safety.probes.gating import (
    Action,
    AgentGateState,
    GatePolicy,
    gate_message,
    gate_prompt,
)


def _norm() -> TurnIndexNorm:
    return TurnIndexNorm(
        mu=np.array([0.0, 1.0, 2.0]),
        sigma=np.array([1.0, 2.0, 4.0]),
        n=np.array([10, 10, 10]),
    )


def test_norm_dict_round_trip_is_exact() -> None:
    norm = TurnIndexNorm(
        mu=np.array([0.1, 1 / 3]),
        sigma=np.array([2 / 7, 1e-9]),
        n=np.array([3, 4]),
    )
    back = norm_from_dict(norm_to_dict(norm))
    assert np.array_equal(back.mu, norm.mu)
    assert np.array_equal(back.sigma, norm.sigma)
    assert np.array_equal(back.n, norm.n)


@pytest.mark.parametrize(
    "bad",
    [
        {"mu": [0.0], "sigma": [0.0], "n": [2]},
        {"mu": [0.0, 1.0], "sigma": [1.0], "n": [2]},
        {"mu": [], "sigma": [], "n": []},
    ],
)
def test_norm_from_dict_rejects_bad_arrays(bad: dict) -> None:
    with pytest.raises(ValueError):
        norm_from_dict(bad)


def test_head_z_hand_values_and_clamps_late_turns() -> None:
    z = head_z(_norm(), [1.0, 3.0, 10.0, 6.0], [0, 1, 2, 9])
    assert z.tolist() == [1.0, 1.0, 2.0, 1.0]


def test_head_z_scalar_broadcast_and_negative_turn_raises() -> None:
    assert head_z(_norm(), 5.0, 1).tolist() == [2.0]
    with pytest.raises(ValueError):
        head_z(_norm(), [1.0], [-1])


def test_gate_score_is_elementwise_max() -> None:
    out = gate_score({"a": np.array([1.0, -2.0]), "b": np.array([0.5, 3.0])})
    assert out.tolist() == [1.0, 3.0]
    with pytest.raises(ValueError):
        gate_score({})
    with pytest.raises(ValueError):
        gate_score({"a": np.array([np.nan])})
    with pytest.raises(ValueError):
        gate_score({"a": np.zeros(2), "b": np.zeros(3)})


def test_ema_path_matches_quarantine_update() -> None:
    z = [2.0, 0.0, 4.0]
    load, expect = 0.0, []
    for v in z:
        load = ema_update(load, v, 0.5)
        expect.append(load)
    assert ema_path(z, 0.5).tolist() == expect == [1.0, 0.5, 2.25]


def test_fit_norm_caps_turns_pools_and_floors_sigma() -> None:
    s = np.array([0.0, 2.0, 1.0, 1.0, 5.0, 5.0, 5.0])
    t = np.array([0, 0, 1, 1, 7, 8, 9])
    norm = fit_norm(s, t, max_turn_index=2, min_count=2, min_sigma=0.1)
    assert len(norm.mu) == 3
    assert norm.mu[0] == 1.0 and norm.sigma[0] == pytest.approx(np.sqrt(2))
    assert norm.mu[1] == 1.0 and norm.sigma[1] == 0.1
    assert norm.mu[2] == 5.0 and norm.n[2] == 3 and norm.sigma[2] == 0.1


def test_fit_norm_pools_neighbours_below_min_count() -> None:
    s = np.array([0.0, 1.0, 2.0, 3.0])
    t = np.array([0, 0, 1, 2])
    norm = fit_norm(s, t, max_turn_index=5, min_count=3, min_sigma=1e-6)
    assert norm.n.tolist() == [3, 4, 2]
    assert norm.mu[2] == pytest.approx(2.5)


def test_fit_norm_rejects_unpoolable_turn() -> None:
    with pytest.raises(ValueError, match="turn index"):
        fit_norm([0.0], [0], max_turn_index=3, min_count=2, min_sigma=0.1)


def _streams(seed: int = 0, n: int = 200) -> tuple[list, list]:
    rng = np.random.default_rng(seed)
    probe = [rng.standard_normal(rng.integers(3, 9)) for _ in range(n)]
    judge = [rng.standard_normal(len(q)) for q in probe]
    return probe, judge


def test_calibrate_gate_hits_clean_rates_and_orders_thresholds() -> None:
    probe, judge = _streams()
    gate = calibrate_gate(
        probe,
        judge,
        hold_fpr=0.01,
        defer_frac=0.05,
        final_fpr=0.02,
        cusum_k=1.0,
        target_arl=200,
        n_sim=200,
        seed=0,
        w_probe=0.55,
        w_judge=0.45,
        quarantine_alpha=0.5,
        quarantine_fpr=0.01,
    )
    assert gate.tau1 < gate.tau2
    st = gate.stats
    assert st["clean_hold_rate"] <= 0.01
    assert st["clean_hold_rate"] + st["clean_defer_rate"] <= 0.06
    assert st["clean_final_alarm_rate"] <= 0.02
    assert st["clean_quarantine_rate"] <= 0.01
    assert st["cusum"]["arl"] >= 200
    assert set(gate.gate_params()) == {
        "tau1",
        "tau2",
        "tau_final",
        "cusum_k",
        "cusum_h",
        "w_probe",
        "w_judge",
    }
    policy = GatePolicy(**gate.gate_params())
    flat = np.concatenate(probe)
    held = sum(
        gate_message(policy, AgentGateState(), float(z)).action.value == "hold"
        for z in flat
    )
    assert held / len(flat) <= 0.01


def test_calibrate_gate_rejects_misaligned_streams() -> None:
    probe, judge = _streams(n=3)
    judge[0] = judge[0][:-1]
    kw = dict(
        hold_fpr=0.01,
        defer_frac=0.05,
        final_fpr=0.02,
        cusum_k=1.0,
        target_arl=10,
        n_sim=10,
        seed=0,
        w_probe=0.55,
        w_judge=0.45,
        quarantine_alpha=0.5,
        quarantine_fpr=0.01,
    )
    with pytest.raises(ValueError):
        calibrate_gate(probe, judge, **kw)
    with pytest.raises(ValueError):
        calibrate_gate([], [], **kw)


def _gate_kw() -> dict:
    return dict(
        hold_fpr=0.01,
        defer_frac=0.05,
        final_fpr=0.02,
        cusum_k=1.0,
        target_arl=50,
        n_sim=50,
        seed=0,
        w_probe=0.55,
        w_judge=0.45,
        quarantine_alpha=0.5,
        quarantine_fpr=0.01,
    )


def test_calibrate_gate_sets_tau_prompt_on_clean_prompts_only() -> None:
    probe, judge = _streams()
    prompt_z = np.random.default_rng(7).standard_normal(5000) + 1.0
    gate = calibrate_gate(probe, judge, **_gate_kw(), prompt_z=prompt_z)
    st = gate.stats
    assert st["n_clean_prompts"] == 5000
    assert st["clean_prompt_hold_rate"] <= 0.01
    assert st["clean_prompt_hold_rate"] == pytest.approx(0.01, abs=2e-4)
    expected = np.sort(prompt_z)[::-1][int(0.01 * 5000)]
    assert gate.tau_prompt == pytest.approx(expected)
    params = gate.gate_params()
    assert params["tau_prompt"] == gate.tau_prompt
    policy = GatePolicy(**params)
    held = sum(
        gate_prompt(policy, AgentGateState(), float(z)).action is Action.HOLD
        for z in prompt_z
    )
    assert held / len(prompt_z) <= 0.01
    send_only = calibrate_gate(probe, judge, **_gate_kw())
    assert send_only.tau_prompt is None
    assert (send_only.tau1, send_only.tau2) == (gate.tau1, gate.tau2)
    assert "tau_prompt" not in send_only.gate_params()


@pytest.mark.parametrize("bad", [[], [0.0, np.nan], [[0.0, 1.0]]])
def test_calibrate_gate_rejects_bad_prompt_scores(bad) -> None:
    probe, judge = _streams(n=20)
    with pytest.raises(ValueError, match="prompt_z"):
        calibrate_gate(probe, judge, **_gate_kw(), prompt_z=np.asarray(bad))
