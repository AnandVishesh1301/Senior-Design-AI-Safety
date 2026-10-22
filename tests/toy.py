"""A toy language model for tests: fixed random distributions per context."""

import numpy as np

from ppw import sampler as sampler_lib

VOCAB = 2000


class ToyModel:
    """Next-token distributions that depend on the previous token.

    Args:
        seed: RNG seed for the distributions.
        concentration: Dirichlet concentration; lower means lower entropy.
    """

    def __init__(self, seed: int = 0, concentration: float = 0.05) -> None:
        rng = np.random.default_rng(seed)
        self._table = rng.dirichlet(
            np.full(VOCAB, concentration), size=VOCAB
        )

    def probs(self, prev: int) -> np.ndarray:
        """Distribution over the next token given the previous one."""
        return self._table[prev]


def generate(
    model: ToyModel,
    sampler: sampler_lib.WatermarkSampler | None,
    length: int,
    rng: np.random.Generator,
    start: int = 0,
) -> list[int]:
    """Generates tokens, with the sampler or plain sampling if None."""
    out: list[int] = []
    prev = start
    for _ in range(length):
        p = model.probs(prev)
        if sampler is None:
            tok = int(rng.choice(VOCAB, p=p))
        else:
            tok = sampler.choose(p, out)
        out.append(tok)
        prev = tok
    return out
