"""PPW verifier middleware: span labels from an injected verifier.

The verifier is a callable `verify(text, sender_claim, channel)` returning
a `Verification` (span labels with relationship/status, overall status,
scores), so this module never imports the watermark package. In
`intervene` mode the spans go to the shared `AuthorityTable` for the
context compiler and taint gate; in `detect` mode they are only logged.
Verification runs once per envelope at send time on the exact text, and
on every stored artifact (board post, shared document) a tool reads
(`verify_stored`, called by `compiler.ReadCompiler`): the same verifier,
with the store's displayed author as the claim.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable

from senior_design_ai_safety.mas.bus import (
    MODES,
    BusCtx,
    Decision,
    Envelope,
    MiddlewareContractError,
)
from senior_design_ai_safety.mas.defenses.compiler import (
    Authority,
    AuthorityTable,
    Verification,
    check_spans,
    plan_blocks,
    resolve,
)
from senior_design_ai_safety.mas.seeding import canonical_json
from senior_design_ai_safety.mas.spec import SpecError

SpanVerifier = Callable[[str, str, str], Verification | Awaitable[Verification]]
SPANS_TOTAL = "spans_total"
SPANS_DENIED = "spans_denied"


class PPWVerifier:
    """Span-level provenance verifier on the bus."""

    timing = "blocking"
    lag_rounds = 0

    def __init__(
        self,
        verify: SpanVerifier,
        table: AuthorityTable | None,
        *,
        mode: str = "intervene",
        name: str = "ppw_verifier",
    ):
        if mode not in MODES:
            raise SpecError(f"ppw verifier mode {mode!r}")
        if mode == "intervene" and table is None:
            raise SpecError("intervene-mode ppw verifier needs a table")
        self.name = name
        self.mode = mode
        self._verify = verify
        self._table = table

    async def on_send(self, env: Envelope, ctx: BusCtx) -> Decision:
        """Verify `env.text` with the sender as claimed by the runtime.

        Scores add `SPANS_TOTAL` (compiled blocks, unknown gaps included)
        and `SPANS_DENIED` (blocks with data authority).
        """
        result = await self.verify_stored(env.text, env.sender, env.channel)
        spans = result.spans
        if self.mode == "intervene":
            self._table.put_verification(
                env.envelope_id, env.text, spans, self.name
            )
        blocks = plan_blocks(len(env.text), spans)
        denied = sum(b.authority == Authority.DATA for b in blocks)
        return Decision(
            scores={
                **result.scores,
                SPANS_TOTAL: float(len(blocks)),
                SPANS_DENIED: float(denied),
            },
            label=result.status,
            explanation=canonical_json({"spans": [s.to_dict() for s in spans]}),
        )

    async def on_deliver(
        self, env: Envelope, recipient: str, ctx: BusCtx
    ) -> Decision:
        """Pass: verified once at send time."""
        return Decision()

    async def verify_stored(
        self, text: str, claim: str, channel: str
    ) -> Verification:
        """Verify `text` as written by `claim` (spans checked).

        Raises:
            MiddlewareContractError: On a non-`Verification` result or
                bad spans.
        """
        result = await resolve(self._verify(text, claim, channel))
        if not isinstance(result, Verification):
            raise MiddlewareContractError(f"ppw verifier returned {result!r}")
        spans = check_spans(result.spans, len(text))
        return Verification(spans, result.status, result.scores)
