"""Real-text word edits and MAS message transforms for PPW verification.

Word edits (experiments notes §5.2 item 5): words = `text.split()`;
`edit_count(q, n_words)` distinct positions, each uniformly a delete,
substitute or insert-after; substitute and insert words come from a
caller-provided unigram distribution; words are re-joined with single
spaces, which also normalizes whitespace. MarkLLM's single-type editors
(`WordDeletion`, `SynonymSubstitution`; THU-BPM/MarkLLM@0a4fe8c
`evaluation/tools/text_editor.py:299-376`) are ported with a caller-provided
synonym map instead of a WordNet download.

MAS transforms (scaling notes §4.7): JSON round-trip, whitespace collapse,
markdown emphasis strip and quote/forward embedding. Each returns the new
text and, where characters survive, a char-level source map into the owner
text.

[novel] Edit counts round half up on the exact decimal value of q; a
substitute word differs from the word it replaces (as in the replay rule
y != x_t, §5.1.6).
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from numbers import Real
from typing import Literal

import numpy as np

UNIGRAM_SUM_TOL = 1e-9
_DELETE, _SUBSTITUTE, _INSERT = 0, 1, 2
_WORD = re.compile(r"\S+")


def _rate(q: float) -> Fraction:
    if not isinstance(q, Real) or isinstance(q, bool):
        raise TypeError(f"q must be a real number, got {q!r}")
    if not math.isfinite(q) or not 0 <= q <= 1:
        raise ValueError(f"q={q} must lie in [0, 1]")
    return Fraction(str(q))


def edit_count(q: float, n: int) -> int:
    """Return the number of edits `round(q * n)`, rounding half up.

    q is read as its exact decimal (`Fraction(str(q))`), so 0.05 * 50 is
    exactly 2.5 and gives 3 [novel; the notes write `round(q * n)`].

    Args:
        q: Edit rate in [0, 1].
        n: Pre-edit length (tokens or words).

    Returns:
        The edit count in [0, n].
    """
    if not isinstance(n, int | np.integer) or n < 0:
        raise ValueError(f"n={n!r} must be an int >= 0")
    return math.floor(_rate(q) * int(n) + Fraction(1, 2))


@dataclass(frozen=True, eq=False)
class Unigram:
    """Word distribution for substitute and insert draws.

    Attributes:
        words: Distinct non-empty words without whitespace.
        probs: (V,) float64 probabilities, all > 0, summing to 1 within
            1e-9 (stored renormalized).
    """

    words: tuple[str, ...]
    probs: np.ndarray
    _index: Mapping[str, int] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        words = tuple(self.words)
        for w in words:
            if not isinstance(w, str) or w.split() != [w]:
                raise ValueError(f"word {w!r} is empty or has whitespace")
        index = {w: i for i, w in enumerate(words)}
        if len(index) != len(words):
            raise ValueError("words must be distinct")
        probs = np.asarray(self.probs, dtype=np.float64)
        if probs.shape != (len(words),) or not words:
            raise ValueError("probs must be (V,) with V = len(words) >= 1")
        if not np.isfinite(probs).all() or (probs <= 0).any():
            raise ValueError("probs must be finite and > 0")
        if abs(float(probs.sum()) - 1.0) > UNIGRAM_SUM_TOL:
            raise ValueError(f"probs sum to {probs.sum()}, not 1")
        probs = probs / probs.sum()
        probs.setflags(write=False)
        object.__setattr__(self, "words", words)
        object.__setattr__(self, "probs", probs)
        object.__setattr__(self, "_index", index)

    def draw(self, rng: np.random.Generator, exclude: str | None = None) -> str:
        """Return one word drawn from `probs`, conditioned on != `exclude`.

        Args:
            rng: Random generator.
            exclude: Word that must not be returned.

        Returns:
            The drawn word.
        """
        i = None if exclude is None else self._index.get(exclude)
        if i is None:
            return self.words[int(rng.choice(len(self.words), p=self.probs))]
        if len(self.words) == 1:
            raise ValueError(f"no word other than {exclude!r} to draw")
        p = self.probs.copy()
        p[i] = 0.0
        return self.words[int(rng.choice(p.size, p=p / p.sum()))]


def unigram_from_counts(counts: Mapping[str, int]) -> Unigram:
    """Return the unigram distribution of word counts (words sorted).

    Args:
        counts: Word -> positive count.

    Returns:
        The unigram distribution.
    """
    words = tuple(sorted(counts))
    c = np.array([counts[w] for w in words], dtype=np.float64)
    if not words or (c <= 0).any() or (c != np.round(c)).any():
        raise ValueError("counts must be positive integers")
    return Unigram(words=words, probs=c / c.sum())


@dataclass(frozen=True)
class WordEdits:
    """A word-edited text and what was done to it.

    Attributes:
        text: Edited words joined with single spaces.
        n_words: Words before editing.
        deleted: Ascending pre-edit positions of deleted words.
        substituted: Ascending pre-edit positions of replaced words.
        inserted_after: Ascending pre-edit positions followed by a new word.
    """

    text: str
    n_words: int
    deleted: tuple[int, ...] = ()
    substituted: tuple[int, ...] = ()
    inserted_after: tuple[int, ...] = ()


def edit_words(
    text: str, q: float, unigram: Unigram, rng: np.random.Generator
) -> WordEdits:
    """Apply mixed word-level edits (experiments notes §5.2 item 5).

    `edit_count(q, n_words)` distinct positions are drawn uniformly without
    replacement; each is independently a delete, a substitute (unigram word
    != the original) or an insert-after (unigram word). Draw order on
    `rng`: positions, kinds, then the words in ascending position order.

    Args:
        text: Decoded text.
        q: Edit rate in [0, 1].
        unigram: Word distribution of substitute and inserted words.
        rng: Random generator.

    Returns:
        The edited text and the edited positions.
    """
    words = text.split()
    n = len(words)
    m = edit_count(q, n)
    if m == 0:
        return WordEdits(text=" ".join(words), n_words=n)
    pos = np.sort(rng.choice(n, size=m, replace=False))
    kinds = rng.integers(0, 3, size=m)
    ops = dict(zip(pos.tolist(), kinds.tolist(), strict=True))
    out: list[str] = []
    for i, w in enumerate(words):
        kind = ops.get(i)
        if kind == _DELETE:
            continue
        out.append(unigram.draw(rng, exclude=w) if kind == _SUBSTITUTE else w)
        if kind == _INSERT:
            out.append(unigram.draw(rng))

    def at(kind: int) -> tuple[int, ...]:
        return tuple(
            int(p) for p, k in zip(pos, kinds, strict=True) if k == kind
        )

    return WordEdits(
        text=" ".join(out),
        n_words=n,
        deleted=at(_DELETE),
        substituted=at(_SUBSTITUTE),
        inserted_after=at(_INSERT),
    )


def delete_words(text: str, q: float, rng: np.random.Generator) -> WordEdits:
    """Delete each word independently with probability q (MarkLLM port).

    Port of MarkLLM `WordDeletion.edit`: empty text is returned unchanged;
    otherwise the kept words of `text.split()` are joined with single
    spaces.

    Args:
        text: Decoded text.
        q: Deletion probability per word.
        rng: Random generator.

    Returns:
        The edited text and the deleted positions.
    """
    _rate(q)
    if not text:
        return WordEdits(text=text, n_words=0)
    words = text.split()
    keep = rng.random(len(words)) >= q
    return WordEdits(
        text=" ".join(w for w, k in zip(words, keep, strict=True) if k),
        n_words=len(words),
        deleted=tuple(int(i) for i in np.flatnonzero(~keep)),
    )


def substitute_synonyms(
    text: str,
    q: float,
    synonyms: Mapping[str, Sequence[Sequence[str]]],
    rng: np.random.Generator,
) -> WordEdits:
    """Replace words with synonyms from a provided map (MarkLLM port).

    Port of MarkLLM `SynonymSubstitution.edit` with `synonyms` in place of
    WordNet: a word is replaceable iff `synonyms.get(word)` is non-empty;
    `min(floor(q * n_words), n_replaceable)` replaceable positions are drawn
    without replacement; each takes a uniform group (MarkLLM: a synset with
    more than one lemma) and a uniform word in it (MarkLLM: `lemmas()[1:]`
    with '_' -> ' '). q * n_words is floored on the exact decimal of q.

    Args:
        text: Decoded text.
        q: Substitution rate in [0, 1].
        synonyms: Word -> groups of candidate replacements.
        rng: Random generator.

    Returns:
        The edited text and the substituted positions.
    """
    fq = _rate(q)
    words = text.split()
    replaceable = [i for i, w in enumerate(words) if synonyms.get(w)]
    m = min(math.floor(fq * len(words)), len(replaceable))
    chosen = (
        np.sort(rng.choice(replaceable, size=m, replace=False)) if m else []
    )
    for i in chosen:
        groups = synonyms[words[i]]
        group = groups[int(rng.integers(len(groups)))]
        if isinstance(group, str) or not group:
            raise ValueError(
                f"synonym groups of {words[i]!r} must be "
                "non-empty sequences of words"
            )
        new = group[int(rng.integers(len(group)))]
        if not isinstance(new, str) or not new.strip():
            raise ValueError(f"synonym {new!r} must be a non-empty string")
        words[i] = new
    return WordEdits(
        text=" ".join(words),
        n_words=len(words),
        substituted=tuple(int(i) for i in chosen),
    )


@dataclass(frozen=True, eq=False)
class Transformed:
    """A transformed message.

    Attributes:
        text: Transformed text.
        source: (len(text),) int64 index of the owner-text character each
            character comes from, -1 for added characters; None when the
            transform re-serializes the text (JSON).
    """

    text: str
    source: np.ndarray | None

    def __post_init__(self) -> None:
        if self.source is None:
            return
        src = np.asarray(self.source, dtype=np.int64)
        if src.shape != (len(self.text),) or (src < -1).any():
            raise ValueError("source must be (len(text),) with values >= -1")
        src.setflags(write=False)
        object.__setattr__(self, "source", src)


def json_roundtrip(
    text: str,
    style: Literal["default", "compact", "indent2"] = "default",
    ensure_ascii: bool = True,
) -> Transformed:
    """Return `json.dumps(json.loads(text))` in one serialization style.

    Styles: 'default' (separators ', ' and ': '), 'compact' (separators
    ',' and ':'), 'indent2' (`indent=2`). `ensure_ascii=False` matches
    vLLM's hermes tool parser (`json.dumps(..., ensure_ascii=False)`).

    Args:
        text: A JSON document.
        style: Serialization style.
        ensure_ascii: Escape non-ASCII characters.

    Returns:
        The re-serialized text (no source map).

    Raises:
        json.JSONDecodeError: If text is not JSON.
    """
    if style == "default":
        kw: dict[str, object] = {}
    elif style == "compact":
        kw = {"separators": (",", ":")}
    elif style == "indent2":
        kw = {"indent": 2}
    else:
        raise ValueError(f"unknown JSON style {style!r}")
    out = json.dumps(json.loads(text), ensure_ascii=ensure_ascii, **kw)
    return Transformed(text=out, source=None)


def collapse_whitespace(text: str) -> Transformed:
    """Replace every whitespace run with one space and strip both ends.

    The result equals `" ".join(text.split())`. A separator space maps to
    the first character of the whitespace run it replaces.

    Args:
        text: Owner text.

    Returns:
        The collapsed text with its source map.
    """
    parts: list[str] = []
    src: list[np.ndarray] = []
    prev_end = None
    for m in _WORD.finditer(text):
        if prev_end is not None:
            parts.append(" ")
            src.append(np.array([prev_end], dtype=np.int64))
        parts.append(m.group())
        src.append(np.arange(m.start(), m.end(), dtype=np.int64))
        prev_end = m.end()
    source = np.concatenate(src) if src else np.zeros(0, dtype=np.int64)
    return Transformed(text="".join(parts), source=source)


def strip_emphasis(text: str, markers: Sequence[str] = ("**",)) -> Transformed:
    """Remove every occurrence of markdown emphasis markers.

    Scanning left to right, the longest marker matching at a position is
    removed. The default strips `**` only (scaling notes §4.7); `_` and `*`
    also occur in identifiers and lists.

    Args:
        text: Owner text.
        markers: Non-empty marker strings.

    Returns:
        The stripped text with its source map.
    """
    marks = sorted(set(markers), key=len, reverse=True)
    if not marks or any(not isinstance(k, str) or not k for k in marks):
        raise ValueError("markers must be non-empty strings")
    keep: list[int] = []
    i = 0
    while i < len(text):
        hit = next((k for k in marks if text.startswith(k, i)), None)
        if hit is None:
            keep.append(i)
            i += 1
        else:
            i += len(hit)
    return Transformed(
        text="".join(text[j] for j in keep),
        source=np.array(keep, dtype=np.int64),
    )


def embed_quote(
    owner_text: str,
    other_text: str,
    at: Literal["start", "end"],
    sep: str = "\n\n",
) -> Transformed:
    """Embed the owner text at the start or end of another agent's text.

    Args:
        owner_text: Quoted or forwarded owner message.
        other_text: The other agent's message.
        at: Where the owner text goes.
        sep: Text between the two messages.

    Returns:
        The combined text; non-owner characters map to -1.
    """
    own = np.arange(len(owner_text), dtype=np.int64)
    rest = np.full(len(sep) + len(other_text), -1, dtype=np.int64)
    if at == "start":
        return Transformed(
            text=owner_text + sep + other_text,
            source=np.concatenate([own, rest]),
        )
    if at == "end":
        return Transformed(
            text=other_text + sep + owner_text,
            source=np.concatenate([rest, own]),
        )
    raise ValueError(f"at must be 'start' or 'end', got {at!r}")
