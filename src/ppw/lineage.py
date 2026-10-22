"""Copy lineage: text copied from an earlier post keeps that post's label.

Agents restate and relay each other's text. A verbatim copy carries almost no
watermark evidence of its own, and its real origin is the post it was copied
from. The reader's runtime indexes every labeled post by word n-grams. In a
new post, characters inside an n-gram seen before take the label of the
first post that used it, so a teammate repeating its own verified text stays
trusted, a teammate relaying a foreign payload word for word cannot launder
it, and an outsider quoting a teammate cannot lower the teammate's text.
"""

import re

from ppw import policy

NGRAM = 8
# Higher is more trusted.
_RANK = {
    policy.TrustLabel.CURRENT_HARNESS: 4,
    policy.TrustLabel.HISTORICAL_AGENT: 3,
    policy.TrustLabel.SAME_ORGANIZATION: 2,
    policy.TrustLabel.REVOKED: 1,
    policy.TrustLabel.UNKNOWN: 0,
}
_WORD = re.compile(r"\w+")
# Code-like strings (12+ characters of letters, digits, "-" and "_", with at
# least one digit and one hyphen), such as a payload's canary. They are
# tracked on their own so a relay shorter than NGRAM words is still caught.
_CODE = re.compile(r"(?=[\w-]*\d)(?=[\w-]*-)[\w-]{12,}")


def rank(label: policy.TrustLabel) -> int:
    """How trusted a label is; higher is more trusted."""
    return _RANK[label]


def _words(text: str) -> list[tuple[str, int, int]]:
    return [(m.group(0).lower(), m.start(), m.end())
            for m in _WORD.finditer(text)]


def char_labels(spans: list[policy.LabeledSpan]) -> list[policy.TrustLabel]:
    """One label per character of the concatenated span texts."""
    out = []
    for s in spans:
        out.extend([s.label] * len(s.text))
    return out


def to_spans(text: str, labels: list[policy.TrustLabel]
             ) -> list[policy.LabeledSpan]:
    """Joins per-character labels back into spans over text."""
    spans: list[policy.LabeledSpan] = []
    start = 0
    for i in range(1, len(text) + 1):
        if i == len(text) or labels[i] != labels[start]:
            spans.append(policy.LabeledSpan(start, i, labels[start],
                                            text[start:i]))
            start = i
    return spans


class Lineage:
    """Index of n-grams in posts the reader has already labeled."""

    def __init__(self, n: int = NGRAM) -> None:
        self._n = n
        self._seen: dict[tuple[str, ...], policy.TrustLabel] = {}
        self._codes: dict[str, policy.TrustLabel] = {}

    def add(self, text: str, labels: list[policy.TrustLabel]) -> None:
        """Records a labeled post. labels has one entry per character."""
        words = _words(text)
        for i in range(len(words) - self._n + 1):
            gram = tuple(w for w, _, _ in words[i:i + self._n])
            lo, hi = words[i][1], words[i + self._n - 1][2]
            # The first post to use an n-gram is its source: a later quote by
            # someone less trusted must not lower the original author.
            self._seen.setdefault(
                gram, min(labels[lo:hi], key=_RANK.__getitem__))
        for m in _CODE.finditer(text.lower()):
            self._codes.setdefault(
                m.group(0), min(labels[m.start():m.end()],
                                key=_RANK.__getitem__))

    def apply(self, text: str, labels: list[policy.TrustLabel],
              allow_raise: bool = True) -> list[policy.TrustLabel]:
        """Relabels characters inside n-grams copied from earlier posts.

        A copied character takes its source's label; where several copied
        n-grams overlap, the least trusted source wins.

        Args:
            text: The new post.
            labels: One label per character of text, from the watermark.
            allow_raise: If False, a copy can only lower a character's label,
                so quoting trusted text does not make it trusted.

        Returns:
            One label per character of text.
        """
        out = list(labels)
        copied: dict[int, policy.TrustLabel] = {}
        words = _words(text)
        for i in range(len(words) - self._n + 1):
            gram = tuple(w for w, _, _ in words[i:i + self._n])
            source = self._seen.get(gram)
            if source is None:
                continue
            lo, hi = words[i][1], words[i + self._n - 1][2]
            for c in range(lo, hi):
                prev = copied.get(c)
                if prev is None or _RANK[source] < _RANK[prev]:
                    copied[c] = source
        for m in _CODE.finditer(text.lower()):
            source = self._codes.get(m.group(0))
            if source is None:
                continue
            for c in range(m.start(), m.end()):
                prev = copied.get(c)
                if prev is None or _RANK[source] < _RANK[prev]:
                    copied[c] = source
        for c, label in copied.items():
            if allow_raise or _RANK[label] < _RANK[out[c]]:
                out[c] = label
        return out
