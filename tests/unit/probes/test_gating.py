from __future__ import annotations

import math

import numpy as np
import pytest

from senior_design_ai_safety.probes.gating import (
    Action,
    AgentGateState,
    GatePolicy,
    calibrate_cascade,
    gate_message,
    gate_prompt,
    resolve_deferred,
)

POLICY = GatePolicy(tau1=1.0, tau2=3.0, tau_final=2.0, cusum_k=0.5, cusum_h=4.0)


@pytest.mark.parametrize(
    ("state", "z", "action", "reason", "quarantined", "cusum"),
    [
        (AgentGateState(), 0.5, Action.DELIVER, "low", False, 0.0),
        (AgentGateState(), 1.0, Action.DELIVER, "low", False, 0.5),
        (AgentGateState(), 2.0, Action.DEFER, "band", False, 1.5),
        (AgentGateState(), 3.0, Action.DEFER, "band", False, 2.5),
        (AgentGateState(), 3.5, Action.HOLD, "high", True, 3.0),
        (AgentGateState(cusum=3.0), 2.0, Action.HOLD, "cusum", True, 4.5),
        (AgentGateState(cusum=3.0), -5.0, Action.DELIVER, "low", False, 0.0),
        (
            AgentGateState(1.0, True),
            -1.0,
            Action.HOLD,
            "quarantined",
            True,
            0.0,
        ),
    ],
)
def test_gate_message_table(state, z, action, reason, quarantined, cusum):
    out = gate_message(POLICY, state, z)
    assert out.action is action
    assert out.reason == reason
    assert out.state.quarantined is quarantined
    assert out.state.cusum == pytest.approx(cusum)
    assert out.z_probe == z


@pytest.mark.parametrize(
    ("z_judge", "action", "z_final"),
    [
        (2.0, Action.DELIVER, 2.0),
        (3.0, Action.HOLD, 2.45),
        (-4.0, Action.DELIVER, -0.7),
    ],
)
def test_resolve_deferred_combines_with_cc_weights(z_judge, action, z_final):
    deferred = gate_message(POLICY, AgentGateState(), 2.0)
    out = resolve_deferred(POLICY, deferred, z_judge)
    assert out.action is action
    assert out.z_final == pytest.approx(z_final)
    assert not out.state.quarantined
    assert out.state == deferred.state


def test_resolve_deferred_rejects_non_deferred_and_nan():
    delivered = gate_message(POLICY, AgentGateState(), 0.0)
    with pytest.raises(ValueError, match="deliver"):
        resolve_deferred(POLICY, delivered, 1.0)
    deferred = gate_message(POLICY, AgentGateState(), 2.0)
    with pytest.raises(ValueError, match="non-finite"):
        resolve_deferred(POLICY, deferred, math.nan)
    with pytest.raises(ValueError, match="non-finite"):
        gate_message(POLICY, AgentGateState(), math.inf)


def test_gate_policy_validation():
    with pytest.raises(ValueError, match="tau1 < tau2"):
        GatePolicy(tau1=3.0, tau2=3.0, tau_final=0.0, cusum_k=0.5, cusum_h=4.0)
    with pytest.raises(ValueError, match="cusum_h"):
        GatePolicy(tau1=0.0, tau2=1.0, tau_final=0.0, cusum_k=0.5, cusum_h=0.0)
    off = GatePolicy(
        tau1=0.0, tau2=1.0, tau_final=0.0, cusum_k=0.0, cusum_h=math.inf
    )
    assert gate_message(off, AgentGateState(1e9), 0.5).action is Action.DEFER


def test_calibrate_cascade_hold_and_defer_rates_on_clean():
    clean = np.random.default_rng(0).permutation(10_000).astype(float)
    tau1, tau2 = calibrate_cascade(clean, hold_fpr=0.001, defer_frac=0.05)
    held = (clean > tau2).mean()
    deferred = ((clean > tau1) & (clean <= tau2)).mean()
    assert held == pytest.approx(0.001)
    assert deferred == pytest.approx(0.05)
    with pytest.raises(ValueError, match="defer_frac"):
        calibrate_cascade(clean, hold_fpr=0.01, defer_frac=0.0)


PROMPT_POLICY = GatePolicy(
    tau1=1.0, tau2=3.0, tau_final=2.0, cusum_k=0.5, cusum_h=4.0, tau_prompt=2.5
)


@pytest.mark.parametrize(
    ("state", "z", "action", "reason", "quarantined"),
    [
        (AgentGateState(1.5), 2.5, Action.DELIVER, "prompt_low", False),
        (AgentGateState(1.5), -9.0, Action.DELIVER, "prompt_low", False),
        (AgentGateState(1.5), 2.6, Action.HOLD, "prompt_high", True),
        (AgentGateState(1.5, True), -9.0, Action.HOLD, "quarantined", True),
    ],
)
def test_gate_prompt_holds_above_tau_prompt_and_keeps_cusum(
    state, z, action, reason, quarantined
):
    out = gate_prompt(PROMPT_POLICY, state, z)
    assert (out.action, out.reason) == (action, reason)
    assert out.state.quarantined is quarantined
    assert out.state.cusum == 1.5
    assert out.z_probe == z


def test_gate_prompt_needs_tau_prompt_and_finite_scores():
    with pytest.raises(ValueError, match="tau_prompt"):
        gate_prompt(POLICY, AgentGateState(), 0.0)
    with pytest.raises(ValueError, match="non-finite"):
        gate_prompt(PROMPT_POLICY, AgentGateState(), math.nan)
    with pytest.raises(ValueError, match="tau_prompt"):
        GatePolicy(
            tau1=0.0,
            tau2=1.0,
            tau_final=0.0,
            cusum_k=0.5,
            cusum_h=4.0,
            tau_prompt=math.inf,
        )
