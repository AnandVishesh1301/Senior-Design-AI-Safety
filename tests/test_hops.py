"""Metadata-loss hops and the signature and text-log baselines."""

import numpy as np

from ppw import baselines
from ppw import hops

_WORDS = ("alpha bravo charlie delta echo foxtrot golf hotel india juliet "
          "kilo lima mike november oscar papa quebec romeo sierra tango "
          "uniform victor whiskey xray yankee zulu").split()


def _text(seed, n=300):
    rng = np.random.default_rng(seed)
    words = [_WORDS[i] for i in rng.integers(len(_WORDS), size=n)]
    sentences = [" ".join(words[i:i + 15]).capitalize() + "."
                 for i in range(0, n, 15)]
    return " ".join(sentences)


def test_normalize_idempotent():
    t = "**Hello**   world\n\n# Title x `code` > quote"
    once = hops.normalize(t)
    assert hops.normalize(once) == once
    assert "*" not in once and "#" not in once and "  " not in once


def test_excerpt_length():
    rng = np.random.default_rng(0)
    toks = list(range(500))
    ex = hops.excerpt(toks, 50, rng)
    assert len(ex) == 50
    assert ex == toks[ex[0]:ex[0] + 50]


def test_edit_zero_is_identity():
    t = _text(1)
    assert hops.edit_words(t, 0.0, np.random.default_rng(0), _WORDS) == t


def test_message_signature_exact_only():
    sig = baselines.MessageSignatures(b"k")
    t = "**Status**: the port is 8432."
    sig.add(t, 7)
    assert sig.lookup(t) == 7
    assert sig.lookup(hops.normalize(t)) is None


def test_sentence_signature_survives_normalize():
    sig = baselines.SentenceSignatures(b"k")
    t = "**Status** update: the staging port is 8432 today. More text here."
    sig.add(t, 7)
    assert sig.lookup(hops.normalize(t)) == 7


def test_ngram_log_survives_10pct_edit():
    log = baselines.NgramLog(b"k")
    t = _text(2)
    log.add(t, 7)
    edited = hops.edit_words(t, 0.1, np.random.default_rng(0), _WORDS)
    assert edited != t
    assert log.lookup(edited) == 7


def test_ngram_log_no_false_match():
    log = baselines.NgramLog(b"k")
    log.add(_text(3), 7)
    assert log.lookup(_text(4)) is None
    assert log.storage_bytes() > 0
