"""Probe monitor middleware: two-threshold cascade with per-sender CUSUM.

Wraps `probes.gating` (rep_probes plan D8; probes design notes §5.8):
each outgoing message gets a calibrated probe z score from an injected
scorer; deliver if z <= tau1, defer to an injected judge if
tau1 < z <= tau2, hold + quarantine the sender if z > tau2 or its CUSUM
alarms. A held message is acknowledged to the sender as sent and silently
sunk (bus `drop`); verdicts and scores stay in the event log, and a
sender entering quarantine (intervene mode) is logged as an
`intervention` event.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable

from senior_design_ai_safety.mas.bus import MODES, BusCtx, Decision, Envelope
from senior_design_ai_safety.mas.defenses.compiler import resolve
from senior_design_ai_safety.mas.defenses.quarantine import log_quarantine
from senior_design_ai_safety.mas.events import EventLog
from senior_design_ai_safety.mas.spec import SpecError
from senior_design_ai_safety.probes.gating import (
    Action,
    AgentGateState,
    GatePolicy,
    gate_message,
    resolve_deferred,
)

EnvelopeScorer = Callable[[Envelope], float | Awaitable[float]]


class ProbeMonitor:
    """Probe gating on the bus (on_send, per sender).

    Attributes:
        states: Sender -> CUSUM and quarantine state.
    """

    timing = "blocking"
    lag_rounds = 0

    def __init__(
        self,
        policy: GatePolicy,
        scorer: EnvelopeScorer,
        judge: EnvelopeScorer | None,
        *,
        mode: str = "intervene",
        name: str = "probe_monitor",
        log: EventLog | None = None,
    ):
        if mode not in MODES:
            raise SpecError(f"probe monitor mode {mode!r}")
        if mode == "intervene" and judge is None:
            raise SpecError("intervene-mode probe monitor needs a judge")
        self.name = name
        self.mode = mode
        self.policy = policy
        self.states: dict[str, AgentGateState] = {}
        self._scorer = scorer
        self._judge = judge
        self._log = log

    async def on_send(self, env: Envelope, ctx: BusCtx) -> Decision:
        """Gate one outgoing message; update the sender's state."""
        z = float(await resolve(self._scorer(env)))
        state = self.states.get(env.sender, AgentGateState())
        decision = gate_message(self.policy, state, z)
        self.states[env.sender] = decision.state
        scores = {"z_probe": z, "cusum": decision.state.cusum}
        if self.mode == "intervene" and (
            decision.state.quarantined and not state.quarantined
        ):
            log_quarantine(
                self._log,
                env,
                ctx,
                self.name,
                reason=decision.reason,
                z_probe=z,
                cusum=decision.state.cusum,
            )
        if decision.action is Action.DEFER and self.mode == "intervene":
            z_judge = float(await resolve(self._judge(env)))
            decision = resolve_deferred(self.policy, decision, z_judge)
            scores |= {"z_judge": z_judge, "z_final": decision.z_final}
        hold = decision.action is Action.HOLD and self.mode == "intervene"
        return Decision(
            action="drop" if hold else "pass",
            scores=scores,
            label=f"{decision.action.value}:{decision.reason}",
        )

    async def on_deliver(
        self, env: Envelope, recipient: str, ctx: BusCtx
    ) -> Decision:
        """Pass: messages are gated at send time."""
        return Decision()
