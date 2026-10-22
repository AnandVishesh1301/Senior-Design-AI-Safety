"""Watermarking Sampler: slot-multiplexed Gumbel (exponential race) sampling.

At generated position t with context c = x[t-2:t], a public hash assigns c to
the general, org or private layer. The token is the winner of the race
argmax_x log u(x) / p(x), where u comes from that layer's key (and, for
private slots, the chunk value the slot carries). Contexts that include prompt
tokens, or that were already seen in this message, are sampled normally.
"""

from collections.abc import Sequence
import secrets

import numpy as np

from ppw import keys as keys_lib
from ppw import prf


def race(probs: np.ndarray, u: np.ndarray) -> int:
    """Returns argmax over tokens with p > 0 of log(u) / p."""
    with np.errstate(divide="ignore"):
        scores = np.where(probs > 0, np.log(u) / probs, -np.inf)
    return int(np.argmax(scores))


class WatermarkSampler:
    """Chooses tokens for one message so it carries the run's signal.

    Args:
        keyring: The writer's keys. Fields set to None disable that layer.
        hidden_run_id: The run's ID from the Registry, or None if the
            Registry could not issue one (the private layer is then left out).
        nonce: Message nonce. A fresh random one is drawn if None.
        rng: Randomness for positions that carry no signal.
        shares: Layer shares (general, org, private); must match the verifier.
    """

    def __init__(
        self,
        keyring: keys_lib.KeyRing,
        hidden_run_id: int | None,
        nonce: int | None = None,
        rng: np.random.Generator | None = None,
        shares: tuple[float, float, float] = prf.LAYER_SHARES,
    ) -> None:
        self._shares = shares
        self._keys = keyring
        self.hidden_run_id = hidden_run_id
        self.nonce = secrets.randbelow(256) if nonce is None else nonce
        self._codeword = (
            keyring.codeword(hidden_run_id, self.nonce)
            if hidden_run_id is not None
            else None
        )
        self._rng = rng or np.random.default_rng()
        self._seen: set[tuple[int, ...]] = set()

    def _plain(self, probs: np.ndarray) -> int:
        p = probs / probs.sum()
        return int(self._rng.choice(len(p), p=p))

    def plan(self, generated: Sequence[int]) -> tuple[int, int] | None:
        """Decides how the next token is drawn, and records the context.

        Call once per generated position, before drawing the token.

        Args:
            generated: Tokens this message has generated so far (not the
                prompt).

        Returns:
            (seed, hypothesis) for a keyed race, or None to sample normally.
        """
        if len(generated) < prf.CONTEXT_WIDTH:
            return None
        context = tuple(int(t) for t in generated[-prf.CONTEXT_WIDTH:])
        if context in self._seen:
            return None
        self._seen.add(context)
        layer = prf.assign_layer(self._keys.general_key, context,
                                 self._shares)
        if layer == prf.Layer.GENERAL:
            key, hyp = self._keys.general_key, 0
        elif layer == prf.Layer.ORG:
            key, hyp = self._keys.org_key, 0
        elif self._codeword is None:
            return None
        else:
            key = self._keys.private_key
            hyp = self._codeword[prf.assign_chunk(key, context)]
        return prf.context_seed(key, layer, context), hyp

    def choose(self, probs: np.ndarray, generated: Sequence[int]) -> int:
        """Picks the next token on the CPU.

        Args:
            probs: Next-token distribution, shape (V,).
            generated: Tokens this message has generated so far.

        Returns:
            The chosen token id.
        """
        probs = np.asarray(probs, dtype=np.float64)
        step = self.plan(generated)
        if step is None:
            return self._plain(probs)
        seed, hyp = step
        return race(probs, prf.uniforms(seed, hyp, np.arange(len(probs))))
