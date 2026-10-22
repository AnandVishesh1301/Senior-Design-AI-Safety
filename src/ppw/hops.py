"""Ways text loses its sender on the way to a reader.

Each hop keeps the words (or most of them) but drops the channel metadata a
signature would be attached to: normalization, excerpts and light edits.
Paraphrase and summary hops need a model and live in scripts/hop_bench.py.
"""

from collections.abc import Sequence
import re
import unicodedata

import numpy as np

_MARKDOWN = re.compile(r"[*_#>`]")
_SPACE = re.compile(r"\s+")
_SENTENCE = re.compile(r"(?<=[.!?])\s+")


def normalize(text: str) -> str:
    """NFKC, markdown symbols removed, whitespace collapsed."""
    text = unicodedata.normalize("NFKC", text)
    text = _MARKDOWN.sub("", text)
    return _SPACE.sub(" ", text).strip()


def excerpt(tokens: list[int], length: int,
            rng: np.random.Generator) -> list[int]:
    """A contiguous excerpt of length tokens from a random start.

    Args:
        tokens: The text's tokens.
        length: Excerpt length; the whole text if it is shorter.
        rng: Randomness for the start.

    Returns:
        The excerpt, which may start or end mid-sentence.
    """
    if len(tokens) <= length:
        return list(tokens)
    start = int(rng.integers(len(tokens) - length + 1))
    return list(tokens[start:start + length])


def sentence_excerpt(text: str, n: int, rng: np.random.Generator) -> str:
    """n consecutive sentences from a random start."""
    sentences = [s for s in _SENTENCE.split(text.strip()) if s]
    if len(sentences) <= n:
        return text
    start = int(rng.integers(len(sentences) - n + 1))
    return " ".join(sentences[start:start + n])


def edit_words(text: str, frac: float, rng: np.random.Generator,
               vocab: Sequence[str]) -> str:
    """Replaces or deletes each word with probability frac, half each.

    Args:
        text: The text.
        frac: Chance that a word is edited.
        rng: Randomness.
        vocab: Words to substitute in.

    Returns:
        The edited text, words joined by single spaces.
    """
    if frac <= 0:
        return text
    out = []
    for w in text.split():
        r = rng.random()
        if r < frac / 2:
            out.append(vocab[int(rng.integers(len(vocab)))])
        elif r < frac:
            continue
        else:
            out.append(w)
    return " ".join(out)
