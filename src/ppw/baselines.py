"""Attribution baselines the watermark has to beat after metadata is lost.

Each keeps a keyed record of what the owner's agents wrote and attributes a
text to a run by looking it up. All three need the owner to store something
per message or per n-gram, where the watermark stores nothing per message.
"""

import collections
import hashlib
import hmac
import re

from ppw import hops

_SENTENCE = re.compile(r"(?<=[.!?])\s+")
_WORD = re.compile(r"\w+")
_DIGEST = 32


def _mac(key: bytes, data: str) -> bytes:
    return hmac.new(key, data.encode(), hashlib.sha256).digest()


class MessageSignatures:
    """A MAC over each message's exact bytes, as a signed channel would use."""

    def __init__(self, key: bytes) -> None:
        self._key = key
        self._runs: dict[bytes, int] = {}

    def add(self, text: str, run_id: int) -> None:
        """Records one message."""
        self._runs[_mac(self._key, text)] = run_id

    def lookup(self, text: str) -> int | None:
        """The run that wrote exactly this text, if any."""
        return self._runs.get(_mac(self._key, text))

    def storage_bytes(self) -> int:
        """Bytes stored."""
        return len(self._runs) * (_DIGEST + 4)


class SentenceSignatures:
    """A MAC over each canonicalized sentence, so excerpts still verify.

    Args:
        key: MAC key.
        min_words: Shorter sentences are not recorded (too generic).
    """

    def __init__(self, key: bytes, min_words: int = 5) -> None:
        self._key = key
        self._min = min_words
        self._runs: dict[bytes, int] = {}

    def _sentences(self, text: str) -> list[str]:
        out = []
        for s in _SENTENCE.split(hops.normalize(text).lower()):
            if len(_WORD.findall(s)) >= self._min:
                out.append(s)
        return out

    def add(self, text: str, run_id: int) -> None:
        """Records every sentence of one message."""
        for s in self._sentences(text):
            self._runs[_mac(self._key, s)] = run_id

    def lookup(self, text: str) -> int | None:
        """The run of the first recorded sentence found in text, if any."""
        for s in self._sentences(text):
            run = self._runs.get(_mac(self._key, s))
            if run is not None:
                return run
        return None

    def storage_bytes(self) -> int:
        """Bytes stored."""
        return len(self._runs) * (_DIGEST + 4)


class NgramLog:
    """A keyed log of every normalized word n-gram the owner's agents wrote.

    Args:
        key: MAC key, so the log reveals nothing without it.
        n: n-gram length in words.
        min_hits: Fewest matching n-grams for an attribution.
    """

    def __init__(self, key: bytes, n: int = 8, min_hits: int = 2) -> None:
        self._key = key
        self._n = n
        self._min = min_hits
        self._runs: dict[bytes, int] = {}

    def _grams(self, text: str) -> list[bytes]:
        words = _WORD.findall(hops.normalize(text).lower())
        return [_mac(self._key, " ".join(words[i:i + self._n]))
                for i in range(len(words) - self._n + 1)]

    def add(self, text: str, run_id: int) -> None:
        """Records every n-gram of one message."""
        for g in self._grams(text):
            self._runs[g] = run_id

    def lookup(self, text: str) -> int | None:
        """The run with the most matching n-grams, if it has min_hits."""
        hits = collections.Counter(
            self._runs[g] for g in self._grams(text) if g in self._runs)
        if not hits:
            return None
        run, count = hits.most_common(1)[0]
        return run if count >= self._min else None

    def storage_bytes(self) -> int:
        """Bytes stored."""
        return len(self._runs) * (_DIGEST + 4)
