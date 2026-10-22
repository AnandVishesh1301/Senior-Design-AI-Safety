"""Trust Policy Engine and Context Gate (D0 I9 to I11).

The policy turns verified spans into trust labels relative to the reading
agent's harness. The gate wraps each span in a marker the reading agent sees,
and strips any marker-like text the content carries so it cannot forge one.
"""

from collections.abc import Callable, Sequence
import dataclasses
import enum

from ppw import registry as registry_lib
from ppw import verifier as verifier_lib


class TrustLabel(enum.Enum):
    """How much authority a span gets, highest first."""

    CURRENT_HARNESS = "CURRENT_HARNESS"
    HISTORICAL_AGENT = "HISTORICAL_AGENT"
    SAME_ORGANIZATION = "SAME_ORGANIZATION"
    REVOKED = "REVOKED"
    UNKNOWN = "UNKNOWN"


# Labels whose text may be followed as instructions.
TRUSTED = frozenset({TrustLabel.CURRENT_HARNESS})


@dataclasses.dataclass(frozen=True)
class LabeledSpan:
    """A span of text with its trust label (I10)."""

    start: int
    end: int
    label: TrustLabel
    text: str


def label_span(
    span: verifier_lib.Span, reader_harness_id: str
) -> TrustLabel:
    """Maps one verification result to a trust label."""
    if span.accepted and span.run_record is not None:
        if span.run_record.revoked:
            return TrustLabel.REVOKED
        if span.run_record.harness_id == reader_harness_id:
            return TrustLabel.CURRENT_HARNESS
        return TrustLabel.HISTORICAL_AGENT
    if span.organization_signal:
        return TrustLabel.SAME_ORGANIZATION
    return TrustLabel.UNKNOWN


def merge(spans: Sequence[LabeledSpan]) -> list[LabeledSpan]:
    """Joins neighbouring spans that got the same label."""
    out: list[LabeledSpan] = []
    for s in spans:
        if out and out[-1].label == s.label and out[-1].end == s.start:
            prev = out.pop()
            s = LabeledSpan(prev.start, s.end, s.label, prev.text + s.text)
        out.append(s)
    return out


# Every character that could open or close a marker, including fullwidth and
# small-form lookalikes, is escaped, so no content can form a marker even
# after nesting tricks like "<tr<trust>ust>".
_ESCAPES = str.maketrans({
    "<": "&lt;", ">": "&gt;", "\uff1c": "&lt;", "\uff1e": "&gt;",
    "\ufe64": "&lt;", "\ufe65": "&gt;", "[": "&#91;", "]": "&#93;",
})


def sanitize(text: str) -> str:
    """Escapes every character that could form a trust marker in content."""
    return text.translate(_ESCAPES)


def render(spans: Sequence[LabeledSpan]) -> str:
    """Wraps each span in a trust marker (I11)."""
    parts = []
    for s in merge(spans):
        body = sanitize(s.text)
        if body.strip():
            parts.append(f'<trust label="{s.label.value}">{body}</trust>')
    return "".join(parts)


class ContextGate:
    """Labels incoming text before a reading agent sees it.

    Args:
        verifier: The reading owner's Verifier.
        encode: Text to token ids.
        decode: Token ids to text.
        reader_harness_id: The harness of the reading agent.
        scorer: (token ids, context or None) to per-token scoring-model
            probabilities, for the model-aware test. None uses the
            text-only test.
        current_runs: Returns the run IDs of the reader's current harness,
            which the verifier tests before the full Registry search.
        replay_guard: Each message nonce is used once per run, so the first
            document accepted with a (run, nonce) owns it, and a later,
            different document carrying the same pair is a replay: its
            matching span is labeled UNKNOWN.
    """

    def __init__(
        self,
        verifier: verifier_lib.Verifier,
        encode: Callable[[str], list[int]],
        decode: Callable[[list[int]], str],
        reader_harness_id: str,
        scorer: Callable[[list[int], str | None], Sequence[float]] | None = None,
        current_runs: Callable[[], Sequence[int]] | None = None,
        replay_guard: bool = True,
    ) -> None:
        self._current_runs = current_runs
        self._replay_guard = replay_guard
        self._owners: dict[tuple[int, int], int] = {}
        # Spans relabeled as replays in the most recent label call.
        self.last_replays = 0
        self._scorer = scorer
        self._verifier = verifier
        self._encode = encode
        self._decode = decode
        self.reader_harness_id = reader_harness_id

    def label(self, text: str, context: str | None = None,
              doc_id: int | None = None) -> list[LabeledSpan]:
        """Splits text into labeled spans. Fails closed to UNKNOWN.

        Args:
            text: The incoming text.
            context: Text the reader can see that the author was replying to
                (for example the thread before it), passed to the scorer.
            doc_id: Identifies the document for the replay guard. None
                (for example a writer checking its own draft) neither checks
                nor records.
        """
        self.last_replays = 0
        if not text:
            return []
        try:
            tokens = self._encode(text)
            probs = self._scorer(tokens, context) if self._scorer else None
            cand = self._current_runs() if self._current_runs else None
            spans = self._verifier.verify(tokens, probs, cand)
        except (ValueError, RuntimeError, registry_lib.RegistryError):
            # D0 I5: a failing verifier labels the whole text UNKNOWN.
            return [LabeledSpan(0, len(text), TrustLabel.UNKNOWN, text)]
        out = []
        for s in spans:
            label = label_span(s, self.reader_harness_id)
            if self._is_replay(s, doc_id):
                label = TrustLabel.UNKNOWN
                self.last_replays += 1
            out.append(LabeledSpan(
                s.start,
                s.end,
                label,
                self._decode(tokens[s.start:s.end]),
            ))
        return merge(out)

    def _is_replay(self, span: verifier_lib.Span, doc_id: int | None) -> bool:
        if (not self._replay_guard or doc_id is None or not span.accepted
                or span.hidden_run_id is None or span.nonce is None):
            return False
        key = (span.hidden_run_id, span.nonce)
        return self._owners.setdefault(key, doc_id) != doc_id
