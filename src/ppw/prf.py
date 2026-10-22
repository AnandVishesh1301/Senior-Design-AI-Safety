"""Keyed pseudorandom functions shared by the sampler and the verifier.

Context seeds come from keyed BLAKE2b. Per-token uniforms expand a seed with
splitmix64, vectorized over either the vocabulary (sampling) or the chunk
hypotheses (verification). As the paper notes, this mixer is fast but not
cryptographic; a hardened build should swap in a cryptographic expansion.
"""

from collections.abc import Sequence
import enum
import hashlib

import numpy as np

CONTEXT_WIDTH = 2
LAYER_SHARES = (0.25, 0.25, 0.50)
NUM_CHUNKS = 3
CHUNK_BITS = 16
NONCE_BITS = 8

_GOLDEN = np.uint64(0x9E3779B97F4A7C15)
_MIX1 = np.uint64(0xBF58476D1CE4E5B9)
_MIX2 = np.uint64(0x94D049BB133111EB)
_TOKEN_SALT = np.uint64(0xD1B54A32D192ED03)


class Layer(enum.IntEnum):
    """Which key owns a scored position."""

    GENERAL = 0
    ORG = 1
    PRIVATE = 2


def keyed_u64(key: bytes, tag: bytes, data: bytes) -> int:
    """Returns a keyed 64-bit hash of tag and data."""
    digest = hashlib.blake2b(tag + b"|" + data, key=key, digest_size=8)
    return int.from_bytes(digest.digest(), "little")


def context_bytes(context: Sequence[int]) -> bytes:
    """Serializes a token context for hashing."""
    return b"".join(int(t).to_bytes(4, "little") for t in context)


def assign_layer(
    general_key: bytes,
    context: Sequence[int],
    shares: tuple[float, float, float] = LAYER_SHARES,
) -> Layer:
    """Assigns a context to one layer using the public (general) key.

    Args:
        general_key: The system-wide key.
        context: The previous CONTEXT_WIDTH tokens.
        shares: Fractions of slots for the general, org and private layers.
            Sampler and verifier must use the same shares.
    """
    r = keyed_u64(general_key, b"layer", context_bytes(context)) / 2.0**64
    if r < shares[0]:
        return Layer.GENERAL
    if r < shares[0] + shares[1]:
        return Layer.ORG
    return Layer.PRIVATE


def assign_chunk(private_key: bytes, context: Sequence[int]) -> int:
    """Picks which codeword chunk a private slot carries."""
    return keyed_u64(private_key, b"chunk", context_bytes(context)) % NUM_CHUNKS


def context_seed(key: bytes, layer: Layer, context: Sequence[int]) -> int:
    """Returns the per-context seed for one layer's uniforms."""
    tag = b"seed%d" % int(layer)
    return keyed_u64(key, tag, context_bytes(context))


def _splitmix(x: np.ndarray) -> np.ndarray:
    x = x + _GOLDEN
    x = (x ^ (x >> np.uint64(30))) * _MIX1
    x = (x ^ (x >> np.uint64(27))) * _MIX2
    return x ^ (x >> np.uint64(31))


def signed(x: int) -> int:
    """A uint64 constant as the int64 with the same bits."""
    return x - (1 << 64) if x >= 1 << 63 else x


def _splitmix_torch(x):
    """splitmix64 on int64 tensors, bit-identical to _splitmix.

    int64 multiply and add wrap like uint64; right shifts are made logical by
    masking off the sign-extended bits.
    """
    def shr(v, k):
        return (v >> k) & ((1 << (64 - k)) - 1)

    x = x + signed(int(_GOLDEN))
    x = (x ^ shr(x, 30)) * signed(int(_MIX1))
    x = (x ^ shr(x, 27)) * signed(int(_MIX2))
    return x ^ shr(x, 31)


def uniforms_torch(seeds, hyps, vocab: int):
    """Keyed uniforms over the whole vocabulary for several rows, in torch.

    Matches uniforms(seed, hyp, arange(vocab)) bit for bit, so the verifier's
    numpy code scores what the GPU sampler drew.

    Args:
        seeds: int64 tensor (R,) of context seeds (uint64 bits).
        hyps: int64 tensor (R,) of hypotheses.
        vocab: Vocabulary size.

    Returns:
        float64 tensor (R, vocab).
    """
    import torch  # pylint: disable=import-outside-toplevel

    tokens = torch.arange(vocab, device=seeds.device, dtype=torch.int64)
    h = _splitmix_torch(hyps * signed(int(_GOLDEN)))
    x = _splitmix_torch(seeds ^ h)[:, None]
    t = _splitmix_torch(tokens * signed(int(_TOKEN_SALT))
                        + signed(int(_GOLDEN)))[None, :]
    z = _splitmix_torch(x ^ t)
    top = (z >> 11) & ((1 << 53) - 1)
    return (top.double() + 0.5) / 2.0**53


def uniforms(
    seed: int,
    hypothesis: int | np.ndarray,
    tokens: int | np.ndarray,
) -> np.ndarray:
    """Keyed uniforms u(x) in (0, 1), broadcast over hypotheses and tokens.

    Args:
        seed: Context seed from context_seed.
        hypothesis: Chunk value (private layer) or 0, scalar or array.
        tokens: Token id or array of token ids.

    Returns:
        Float64 array of uniforms with the broadcast shape of the inputs.
    """
    with np.errstate(over="ignore"):
        h = np.asarray(hypothesis, dtype=np.uint64)
        t = np.asarray(tokens, dtype=np.uint64)
        x = _splitmix(np.uint64(seed) ^ _splitmix(h * _GOLDEN))
        z = _splitmix(x ^ _splitmix(t * _TOKEN_SALT + _GOLDEN))
    return ((z >> np.uint64(11)).astype(np.float64) + 0.5) / 2.0**53
