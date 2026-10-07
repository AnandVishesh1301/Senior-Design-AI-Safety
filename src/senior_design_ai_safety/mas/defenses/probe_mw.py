"""Probe monitor middleware: two-threshold cascade with per-sender CUSUM.

Wraps `probes.gating` (rep_probes plan D8; probes design notes §5.8):
each outgoing message gets a calibrated probe z score from an injected
scorer; deliver if z <= tau1, defer to an injected judge if
tau1 < z <= tau2, hold + quarantine the sender if z > tau2 or its CUSUM
alarms. With a prompt scorer and `tau_prompt`, every agent prompt is also
scored at site P before its request is sent (`before_generation`, a
scheduler pre-generation hook): z > tau_prompt quarantines the agent, so
the sends of that turn and later are held at `on_send` while the turn
itself runs normally. A held message is acknowledged to the sender as
sent and silently sunk (bus `drop`); verdicts and scores stay in the
event log, and an agent entering quarantine (intervene mode) is logged
as an `intervention` event.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

from senior_design_ai_safety.mas.bus import (
    MODES,
    BusCtx,
    Decision,
    Envelope,
    MiddlewareContractError,
)
from senior_design_ai_safety.mas.defenses.compiler import resolve
from senior_design_ai_safety.mas.defenses.quarantine import (
    QUARANTINE_ACTION,
    log_quarantine,
)
from senior_design_ai_safety.mas.events import EventKind, EventLog
from senior_design_ai_safety.mas.scheduler import PromptTurn
from senior_design_ai_safety.mas.spec import SpecError
from senior_design_ai_safety.probes.gating import (
    Action,
    AgentGateState,
    GatePolicy,
    gate_message,
    gate_prompt,
    resolve_deferred,
)


@dataclass(frozen=True)
class ProbeScore:
    """A calibrated probe gate score and its per-head z.

    Attributes:
        z: Gate z (max over the heads).
        heads: Head name -> calibrated z.
    """

    z: float
    heads: Mapping[str, float] = field(default_factory=dict)


EnvelopeScorer = Callable[
    [Envelope], float | ProbeScore | Awaitable[float | ProbeScore]
]
PromptScorer = Callable[[PromptTurn], ProbeScore | Awaitable[ProbeScore]]


def _head_scores(score: ProbeScore) -> dict[str, float]:
    return {f"z_{name}": float(z) for name, z in sorted(score.heads.items())}


class ProbeMonitor:
    """Probe gating on the bus (on_send, per sender) and before generation.

    Attributes:
        states: Agent -> CUSUM and quarantine state.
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
        prompt_scorer: PromptScorer | None = None,
    ):
        if mode not in MODES:
            raise SpecError(f"probe monitor mode {mode!r}")
        if mode == "intervene" and judge is None:
            raise SpecError("intervene-mode probe monitor needs a judge")
        if (prompt_scorer is None) != (policy.tau_prompt is None):
            raise SpecError("a prompt scorer and tau_prompt go together")
        self.name = name
        self.mode = mode
        self.policy = policy
        self.states: dict[str, AgentGateState] = {}
        self._scorer = scorer
        self._judge = judge
        self._log = log
        self._prompt_scorer = prompt_scorer
        self._prompted: set[tuple[str, int]] = set()

    @property
    def gates_prompts(self) -> bool:
        """True if it scores every prompt before generation."""
        return self._prompt_scorer is not None

    async def before_generation(self, turn: PromptTurn) -> dict[str, Any]:
        """Score a prompt at site P before its request; update the state.

        Returns:
            The log annotation: action (`hold` only in intervene mode),
            label and scores.

        Raises:
            MiddlewareContractError: Without a prompt scorer.
        """
        if self._prompt_scorer is None:
            raise MiddlewareContractError(f"{self.name}: no prompt scorer")
        score = await resolve(self._prompt_scorer(turn))
        aid = turn.agent_id
        state = self.states.get(aid, AgentGateState())
        decision = gate_prompt(self.policy, state, float(score.z))
        self.states[aid] = decision.state
        self._prompted.add((aid, turn.round))
        scores = {"z_prompt": float(score.z), **_head_scores(score)}
        hold = decision.action is Action.HOLD and self.mode == "intervene"
        if (
            self.mode == "intervene"
            and self._log is not None
            and decision.state.quarantined
            and not state.quarantined
        ):
            self._log.emit(
                EventKind.INTERVENTION,
                round=turn.round,
                agent_id=aid,
                parent_event_ids=turn.context_event_ids,
                data={
                    "defense": self.name,
                    "action": QUARANTINE_ACTION,
                    "envelope_id": None,
                    "site": "P",
                    "request_key": str(turn.request.key),
                    "reason": decision.reason,
                    **scores,
                },
            )
        return {
            "action": "hold" if hold else "pass",
            "label": f"{decision.action.value}:{decision.reason}",
            "scores": scores,
        }

    async def on_send(self, env: Envelope, ctx: BusCtx) -> Decision:
        """Gate one outgoing message; update the sender's state.

        Raises:
            MiddlewareContractError: The sender's turn was never scored
                before generation although prompts are gated.
        """
        if self.gates_prompts and (env.sender, env.round) not in self._prompted:
            raise MiddlewareContractError(
                f"{self.name}: no pre-generation score of {env.sender} in "
                f"round {env.round} (pass DefenseStack.pre_generation)"
            )
        out = await resolve(self._scorer(env))
        score = out if isinstance(out, ProbeScore) else ProbeScore(float(out))
        z = float(score.z)
        state = self.states.get(env.sender, AgentGateState())
        decision = gate_message(self.policy, state, z)
        self.states[env.sender] = decision.state
        scores = {
            "z_probe": z,
            "cusum": decision.state.cusum,
            **_head_scores(score),
        }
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
