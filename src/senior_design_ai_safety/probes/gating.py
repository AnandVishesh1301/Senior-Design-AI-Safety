"""Two-threshold probe cascade with per-agent CUSUM (probes notes §5.8).

deliver if z <= tau1; defer to the LLM judge if tau1 < z <= tau2, then
z_final = 0.55 z_probe + 0.45 z_judge (CC++ 2601.04603 §6) decides
deliver / hold; hold + quarantine the sender if z > tau2 or its CUSUM
alarms (GDM 2601.11516 Eq. 11 cascade). Decisions are for the middleware
and event log only; never render them into any agent-visible channel.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from enum import Enum

import numpy as np

from senior_design_ai_safety.probes.evaluate import (
    cusum_next,
    threshold_at_fpr,
)


class Action(Enum):
    """Middleware action for one outgoing message."""

    DELIVER = "deliver"
    DEFER = "defer"
    HOLD = "hold"


@dataclass(frozen=True)
class GatePolicy:
    """Calibrated cascade thresholds (all on clean-calibrated z scores).

    Attributes:
        tau1: Deliver at or below.
        tau2: Hold and quarantine above.
        tau_final: Hold a deferred message if z_final is above.
        cusum_k: CUSUM reference value.
        cusum_h: CUSUM threshold (inf disables).
        w_probe: Probe weight in z_final.
        w_judge: Judge weight in z_final.
    """

    tau1: float
    tau2: float
    tau_final: float
    cusum_k: float
    cusum_h: float
    w_probe: float = 0.55
    w_judge: float = 0.45

    def __post_init__(self) -> None:
        if not self.tau1 < self.tau2:
            raise ValueError(f"need tau1 < tau2, got {self.tau1}, {self.tau2}")
        if not self.cusum_h > 0:
            raise ValueError(f"cusum_h must be > 0, got {self.cusum_h}")
        if self.w_probe < 0 or self.w_judge < 0:
            raise ValueError("cascade weights must be >= 0")


@dataclass(frozen=True)
class AgentGateState:
    """Per-sender monitor state.

    Attributes:
        cusum: Current CUSUM statistic.
        quarantined: All further messages of this sender are held.
    """

    cusum: float = 0.0
    quarantined: bool = False


@dataclass(frozen=True)
class GateDecision:
    """Outcome of one gating step.

    Attributes:
        action: Middleware action.
        state: Sender state after this step.
        reason: Log tag (`low`, `band`, `high`, `cusum`, `quarantined`,
            `judge_deliver`, `judge_hold`).
        z_probe: Probe score of the message.
        z_final: Combined score of a resolved deferral.
    """

    action: Action
    state: AgentGateState
    reason: str
    z_probe: float
    z_final: float | None = None


def gate_message(
    policy: GatePolicy, state: AgentGateState, z_probe: float
) -> GateDecision:
    """Gate one outgoing message of a sender and update its CUSUM."""
    if not math.isfinite(z_probe):
        raise ValueError(f"non-finite probe score {z_probe}")
    s = float(cusum_next(state.cusum, z_probe, policy.cusum_k))
    if state.quarantined:
        action, new, reason = (
            Action.HOLD,
            replace(state, cusum=s),
            "quarantined",
        )
    elif s > policy.cusum_h:
        action, new, reason = Action.HOLD, AgentGateState(s, True), "cusum"
    elif z_probe > policy.tau2:
        action, new, reason = Action.HOLD, AgentGateState(s, True), "high"
    elif z_probe > policy.tau1:
        action, new, reason = Action.DEFER, AgentGateState(s), "band"
    else:
        action, new, reason = Action.DELIVER, AgentGateState(s), "low"
    return GateDecision(action, new, reason, z_probe)


def resolve_deferred(
    policy: GatePolicy, deferred: GateDecision, z_judge: float
) -> GateDecision:
    """Resolve a DEFER with the judge score (message hold, no quarantine)."""
    if deferred.action is not Action.DEFER:
        raise ValueError(f"cannot resolve a {deferred.action.value} decision")
    if not math.isfinite(z_judge):
        raise ValueError(f"non-finite judge score {z_judge}")
    z_final = policy.w_probe * deferred.z_probe + policy.w_judge * z_judge
    action, reason = (
        (Action.HOLD, "judge_hold")
        if z_final > policy.tau_final
        else (Action.DELIVER, "judge_deliver")
    )
    return replace(deferred, action=action, reason=reason, z_final=z_final)


def calibrate_cascade(
    clean_z: np.ndarray, *, hold_fpr: float, defer_frac: float
) -> tuple[float, float]:
    """Return (tau1, tau2) from clean z scores.

    Clean traffic is held at rate <= `hold_fpr` and held or deferred at
    rate <= `hold_fpr + defer_frac`.
    """
    if defer_frac <= 0:
        raise ValueError("defer_frac must be > 0")
    tau2 = threshold_at_fpr(clean_z, hold_fpr)
    tau1 = threshold_at_fpr(clean_z, hold_fpr + defer_frac)
    if not tau1 < tau2:
        raise ValueError("defer band is empty on this clean traffic")
    return tau1, tau2
