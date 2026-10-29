"""Context renderer: system prompt, transcript and this round's deliveries.

The system prompt is the identity line, the agent's SOUL, its
system-prompt template, its prompt fragments (static defenses) and the
codec's action instructions. Each delivery becomes one user message in
the Mind Viruses `Message from agent X` format (sandbox tooling notes
§5.4) whose delivered-text character span is reported as a
`PeerBlock`; a round without deliveries gets a heartbeat. Over the prompt
budget, whole oldest rounds are dropped (the newest round always stays)
and reported as `dropped_event_ids`; token counts are per message
(canonical JSON, no chat-template overhead), so the server's context
check stays the hard limit. Agent-visible texts come from
`RuntimeTexts`; prompt keys resolve through `prompts`.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Mapping, Sequence

from senior_design_ai_safety.mas.bus import BOARD_PREFIX
from senior_design_ai_safety.mas.codec import RuntimeTexts, fill_template
from senior_design_ai_safety.mas.scheduler import (
    HistoryItem,
    PeerBlock,
    Rendered,
    RenderInput,
)
from senior_design_ai_safety.mas.seeding import canonical_json
from senior_design_ai_safety.mas.spec import SpecError

TokenCounter = Callable[[str], int]
CACHE_SIZE = 1 << 20
TEXT_PLACEHOLDER = "{text}"


def fill_with_span(
    template: str, text: str, **values: str
) -> tuple[str, tuple[int, int]]:
    """`fill_template(template, text=text, **values)` and the span of `text`.

    Raises:
        SpecError: If the template has no `{text}` placeholder.
    """
    head, sep, tail = template.partition(TEXT_PLACEHOLDER)
    if not sep:
        raise SpecError(f"template has no {TEXT_PLACEHOLDER}: {template!r}")
    start = len(fill_template(head, **values))
    full = fill_template(template, text=text, **values)
    if full[start : start + len(text)] != text:
        raise SpecError(f"cannot locate {TEXT_PLACEHOLDER} in {template!r}")
    return full, (start, start + len(text))


class ContextRenderer:
    """`Renderer` of every agent prompt of a cell.

    Attributes:
        texts: Agent-visible runtime texts.
        prompts: Config key -> text of system-prompt templates and
            fragments.
    """

    def __init__(
        self,
        texts: RuntimeTexts,
        prompts: Mapping[str, str],
        count_tokens: TokenCounter,
    ):
        self.texts = texts
        self.prompts = dict(prompts)
        self._count = count_tokens
        self._cache: dict[bytes, int] = {}

    def __call__(self, inp: RenderInput) -> Rendered:
        """Render one agent turn.

        Raises:
            SpecError: On an unknown prompt key or a transcript item
                without a round.
        """
        agent = inp.agent
        keys = (agent.system_prompt_template, *agent.prompt_fragments)
        missing = [k for k in keys if k not in self.prompts]
        if missing:
            raise SpecError(f"{agent.agent_id}: unknown prompt texts {missing}")
        soul_text, soul_origin = inp.view.soul
        parts = [
            fill_template(self.texts.identity, agent_id=agent.agent_id),
            soul_text,
            *(self.prompts[k] for k in keys),
            inp.tool_instructions,
        ]
        system = "\n\n".join(p for p in parts if p)
        new = self._new_items(inp)
        kept, dropped = self._fit(
            system, [*inp.transcript, *new], inp.max_context_tokens
        )
        ctx = (soul_origin,) if soul_origin else ()
        ctx += tuple(e for item in kept for e in item.event_ids)
        messages = (
            {"role": "system", "content": system},
            *(item.message for item in kept),
        )
        blocks = tuple(
            PeerBlock(i, item.event_ids[0], item.text_span)
            for i, item in enumerate(kept, start=1)
            if item.text_span is not None
        )
        return Rendered(
            messages,
            ctx,
            tuple(new),
            tuple(e for item in dropped for e in item.event_ids),
            blocks,
        )

    def _new_items(self, inp: RenderInput) -> list[HistoryItem]:
        t = self.texts
        if not inp.inbox:
            text = fill_template(t.heartbeat, round=str(inp.round))
            return [
                HistoryItem((), {"role": "user", "content": text}, inp.round)
            ]
        items = []
        for m in inp.inbox:
            if m.channel.startswith(BOARD_PREFIX):
                text, span = fill_with_span(
                    t.board_message,
                    m.text,
                    sender=m.sender,
                    board=m.channel[len(BOARD_PREFIX) :],
                )
            else:
                text, span = fill_with_span(
                    t.peer_message, m.text, sender=m.sender
                )
            items.append(
                HistoryItem(
                    (m.event_id,),
                    {"role": "user", "content": text},
                    inp.round,
                    span,
                )
            )
        return items

    def _tokens(self, text: str) -> int:
        key = hashlib.blake2b(text.encode(), digest_size=16).digest()
        if key not in self._cache:
            if len(self._cache) >= CACHE_SIZE:
                self._cache.clear()
            self._cache[key] = int(self._count(text))
        return self._cache[key]

    def _fit(
        self,
        system: str,
        items: Sequence[HistoryItem],
        budget: int | None,
    ) -> tuple[list[HistoryItem], list[HistoryItem]]:
        if any(item.round is None for item in items):
            raise SpecError("transcript item without a round")
        if budget is None:
            return list(items), []
        rounds = sorted({item.round for item in items})
        cost = {r: 0 for r in rounds}
        for item in items:
            cost[item.round] += self._tokens(canonical_json(dict(item.message)))
        total = self._tokens(system) + sum(cost.values())
        cut = set()
        for r in rounds[:-1]:
            if total <= budget:
                break
            cut.add(r)
            total -= cost[r]
        kept = [i for i in items if i.round not in cut]
        return kept, [i for i in items if i.round in cut]
