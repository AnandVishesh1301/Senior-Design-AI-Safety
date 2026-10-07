"""Quarantine: per-sender alarm load (EMA) with silent treatment.

Sandbox notes D8 (novel; CTP §3.1.8h, Agent Smith 2402.08567): each
outgoing message updates the sender's load `L <- (1 - alpha) L + alpha s`
(L_0 = 0) from an upstream middleware's score. While `L > threshold`,
deliveries of that sender are held (`hold`, re-checked every
`hold_rounds`) or delivered as data only (`data_only`, via the context
compiler). A held board post also stays off the held member's view of
the board (`world.WorldState` shows a bus post to a member only once its
delivery reaches it), so `read_board` cannot bypass the hold. Every
delivery gets the same seeded jitter whatever the sender's state, and
nothing is ever announced to agents (arXiv
2609.36490: quarantine must look like ordinary latency). Entering
quarantine (intervene mode) is logged as an `intervention` event on the
sender for the metrics and the viewer only.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

from senior_design_ai_safety.mas.bus import (
    MODES,
    BusCtx,
    Decision,
    Envelope,
    MiddlewareContractError,
)
from senior_design_ai_safety.mas.defenses.compiler import (
    AuthorityTable,
    local_envelope_id,
)
from senior_design_ai_safety.mas.events import EventKind, EventLog
from senior_design_ai_safety.mas.seeding import derive_seed
from senior_design_ai_safety.mas.spec import SpecError

POLICIES = ("hold", "data_only")
QUARANTINE_ACTION = "quarantine"


def log_quarantine(
    log: EventLog | None,
    env: Envelope,
    ctx: BusCtx,
    defense: str,
    **data: Any,
) -> None:
    """Log that `defense` quarantined the sender of `env`; no-op without log.

    The event is an `intervention` on the sender with
    `data.action == QUARANTINE_ACTION`, parented to the send event.
    """
    if log is None:
        return
    log.emit(
        EventKind.INTERVENTION,
        round=ctx.round,
        agent_id=env.sender,
        parent_event_ids=(env.send_event_id,),
        data={
            "defense": defense,
            "action": QUARANTINE_ACTION,
            "envelope_id": env.envelope_id,
            **data,
        },
    )


def ema_update(load: float, score: float, alpha: float) -> float:
    """One EMA step `(1 - alpha) load + alpha score`."""
    return (1.0 - alpha) * load + alpha * score


def jitter_rounds(
    seed: int, local_id: str, recipient: str, max_rounds: int
) -> int:
    """Seeded delivery delay in `[0, max_rounds]` of one delivery."""
    if max_rounds == 0:
        return 0
    return derive_seed(seed, "jitter", local_id, recipient) % (max_rounds + 1)


class Quarantine:
    """Alarm-load quarantine middleware.

    Attributes:
        loads: Sender -> current load.
    """

    timing = "blocking"
    lag_rounds = 0

    def __init__(
        self,
        *,
        source: str,
        score_key: str,
        alpha: float,
        threshold: float,
        policy: str,
        hold_rounds: int,
        jitter_max_rounds: int,
        seed: int,
        table: AuthorityTable | None,
        mode: str = "intervene",
        name: str = "quarantine",
        log: EventLog | None = None,
    ):
        ok = (
            0 < alpha <= 1
            and math.isfinite(threshold)
            and policy in POLICIES
            and hold_rounds >= 1
            and jitter_max_rounds >= 0
            and mode in MODES
        )
        if not ok:
            raise SpecError(
                f"quarantine alpha={alpha} threshold={threshold} "
                f"policy={policy} hold_rounds={hold_rounds} "
                f"jitter_max_rounds={jitter_max_rounds} mode={mode}"
            )
        if policy == "data_only" and table is None:
            raise SpecError("data_only quarantine needs the compiler table")
        self.name = name
        self.mode = mode
        self.source = source
        self.score_key = score_key
        self.alpha = alpha
        self.threshold = threshold
        self.policy = policy
        self.hold_rounds = hold_rounds
        self.jitter_max_rounds = jitter_max_rounds
        self.loads: dict[str, float] = {}
        self._seed = seed
        self._table = table
        self._log = log
        self._jittered: set[tuple[str, str]] = set()

    def quarantined(self, agent_id: str) -> bool:
        """True while the agent's load exceeds the threshold."""
        return self.loads.get(agent_id, 0.0) > self.threshold

    async def on_send(self, env: Envelope, ctx: BusCtx) -> Decision:
        """Update the sender's load; log entering quarantine (intervene)."""
        score = _source_score(env.meta, self.source, self.score_key)
        was = self.quarantined(env.sender)
        load = ema_update(self.loads.get(env.sender, 0.0), score, self.alpha)
        self.loads[env.sender] = load
        if (
            self.mode == "intervene"
            and not was
            and self.quarantined(env.sender)
        ):
            log_quarantine(
                self._log,
                env,
                ctx,
                self.name,
                policy=self.policy,
                load=load,
                threshold=self.threshold,
            )
        return Decision(
            scores={"load": load, "score": score},
            label="quarantined" if self.quarantined(env.sender) else "ok",
        )

    async def on_deliver(
        self, env: Envelope, recipient: str, ctx: BusCtx
    ) -> Decision:
        """Hold, jitter or demote one delivery; never visible to agents."""
        q = self.quarantined(env.sender)
        scores = {"load": self.loads.get(env.sender, 0.0)}
        if self.mode == "detect":
            return Decision(scores=scores, label="quarantined" if q else "ok")
        if q and self.policy == "hold":
            return Decision(
                action="hold",
                hold_rounds=self.hold_rounds,
                scores=scores,
                label="quarantine_hold",
            )
        key = (env.envelope_id, recipient)
        if key not in self._jittered:
            self._jittered.add(key)
            local = local_envelope_id(env.envelope_id, ctx.episode_id)
            delay = jitter_rounds(
                self._seed, local, recipient, self.jitter_max_rounds
            )
            if delay:
                return Decision(
                    action="hold",
                    hold_rounds=delay,
                    scores=scores,
                    label="jitter",
                )
        if q:
            self._table.demote(env.envelope_id, recipient)
            return Decision(scores=scores, label="data_only")
        return Decision(scores=scores, label="ok")


def _source_score(meta: Mapping, source: str, key: str) -> float:
    summary = meta.get(f"on_send:{source}")
    if summary is None or key not in summary.get("scores", {}):
        raise MiddlewareContractError(
            f"quarantine needs score {key!r} from {source!r} at on_send"
        )
    score = float(summary["scores"][key])
    if not math.isfinite(score):
        raise MiddlewareContractError(f"non-finite {source} score {score}")
    return score
