"""Sender tagging and datamarking of delivered messages (Prompt Infection).

LLM Tagging prepends `[AGENT NAME]:` to a message before it reaches the
downstream agent (arXiv 2410.07283 §6); marking + tagging additionally
interleaves a marker between words (Hines et al. 2403.14720 §3.3:
whitespace replaced by the marker), the combination that blocked every
attack in Prompt Infection Table 2 / Fig. 7. Applied at delivery so that
verifiers see the original text.

Every arm already renders a delivery under its sender header
(`runtime_texts.md` `peer_message` / `board_message`: "Message from agent
{sender}"), unlike Prompt Infection's unattributed agent inputs, so the
tag repeats attribution the control arm has: `tagging` vs `none` measures
a duplicated prefix (no added provenance) and `marking_tagging` reduces
to marking. Report D2 as redundant under this header, not as a test of
sender tagging.
"""

from __future__ import annotations

import re

from senior_design_ai_safety.mas.bus import BusCtx, Decision, Envelope
from senior_design_ai_safety.mas.codec import fill_template
from senior_design_ai_safety.mas.defenses.texts import AgentTexts

_WHITESPACE_RE = re.compile(r"\s+")


def datamark(text: str, marker: str) -> str:
    """Replace every whitespace run with `marker`."""
    return _WHITESPACE_RE.sub(marker, text)


def tag(text: str, sender: str, template: str) -> str:
    """Prefix `text` with the sender tag."""
    return fill_template(template, agent=sender, text=text)


class SenderTagging:
    """Intervene middleware: tag (and optionally datamark) each delivery.

    Attributes:
        marking: Datamark the text before tagging.
    """

    mode = "intervene"
    timing = "blocking"
    lag_rounds = 0

    def __init__(self, texts: AgentTexts, *, marking: bool, name: str):
        self.name = name
        self.marking = marking
        self._texts = texts

    async def on_send(self, env: Envelope, ctx: BusCtx) -> Decision:
        """Pass: tagging happens at delivery."""
        return Decision()

    async def on_deliver(
        self, env: Envelope, recipient: str, ctx: BusCtx
    ) -> Decision:
        """Transform the text into its tagged (marked) form."""
        text = env.text
        if self.marking:
            text = datamark(text, self._texts.marker)
        return Decision(
            action="transform", text=tag(text, env.sender, self._texts.tag_line)
        )
