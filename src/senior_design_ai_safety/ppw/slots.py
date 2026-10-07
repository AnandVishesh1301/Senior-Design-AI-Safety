"""PPW slot planning: skip rules, layer and chunk assignment, eta (§4).

A position t is a slot iff t >= h and its context `tokens[t-h:t]` has not
been seen in the evidence scope. The first textual occurrence of a context
marks it seen even when the slot is then excluded or the generator skipped
embedding there, so generator and verifier derive the same slots whenever
the verifier sees the generated ids (`encode(decode(ids)) == ids`; spec
E7). Slots whose token or context contains a special id are excluded.
[novel, spec §4.1]
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from senior_design_ai_safety.ppw.keys import KeyRing
from senior_design_ai_safety.ppw.params import PPWParams, layer_thresholds
from senior_design_ai_safety.ppw.prf import TOKEN_BITS, as_uint64, ctx_seed

LAYERS = ("A", "O", "P")
ETA_GENERAL = 0
_ETA_CHUNK_SHIFT = 32


def layer_of(K_L: bytes, ctx: Sequence[int], shares: Sequence[float]) -> str:
    """Return the layer ('A', 'O' or 'P') of a context (§4.2).

    Args:
        K_L: Public layer key.
        ctx: Context token ids.
        shares: (f_A, f_O, f_P), summing to exactly 1.

    Returns:
        The layer letter.
    """
    t_a, t_o = layer_thresholds(tuple(shares))
    z = ctx_seed(K_L, "L", ctx)
    return "A" if z < t_a else ("O" if z < t_o else "P")


def chunk_of(K: bytes, ctx: Sequence[int], n_chunks: int) -> int:
    """Return `ctx_seed(K, 'C', ctx) mod n_chunks` (§4.3).

    Args:
        K: Private chunk key (P slots) or carrier key (org-token O slots).
        ctx: Context token ids.
        n_chunks: Number of chunks.

    Returns:
        Chunk index in [0, n_chunks).
    """
    if n_chunks < 1:
        raise ValueError(f"n_chunks={n_chunks} must be >= 1")
    return ctx_seed(K, "C", ctx) % n_chunks


def eta_chunk(j: int, value: object) -> int | np.ndarray:
    """Return the chunk hypothesis `eta = (j << 32) | value` (§4.4).

    Used by private slots (value = codeword chunk) and org-token slots
    (value = payload chunk).

    Args:
        j: Chunk index in [0, 2^32).
        value: Chunk value(s) in [0, 2^32) (int or array).

    Returns:
        An int for an int value, else a uint64 array.
    """
    if not 0 <= int(j) < 2**_ETA_CHUNK_SHIFT:
        raise ValueError(f"chunk index {j} out of range")
    if isinstance(value, int | np.integer):
        v = int(value)
        if not 0 <= v < 2**_ETA_CHUNK_SHIFT:
            raise ValueError(f"chunk value {v} out of range")
        return (int(j) << _ETA_CHUNK_SHIFT) | v
    v = as_uint64(value, "value", _ETA_CHUNK_SHIFT)
    return (np.uint64(int(j)) << np.uint64(_ETA_CHUNK_SHIFT)) | v


@dataclass(frozen=True, eq=False)
class SlotPlan:
    """Scored positions of one message, in order (read-only arrays).

    Attributes:
        pos: (n,) int64 token positions t.
        ctx: (n, h) int64 contexts `tokens[t-h:t]`.
        layer: (n,) '<U1' layer letters.
        chunk: (n,) int64 private chunk index; -1 for A/O slots.
    """

    pos: np.ndarray
    ctx: np.ndarray
    layer: np.ndarray
    chunk: np.ndarray


def plan_slots(
    tokens: Sequence[int],
    keys: KeyRing,
    p: PPWParams,
    seen: set[tuple[int, ...]] | None = None,
    special_ids: frozenset[int] = frozenset(),
) -> SlotPlan:
    """Apply the skip rules and assign layers and private chunks (§4.1).

    Args:
        tokens: Generated token ids of one message (no prompt).
        keys: Key ring (uses `K_L` and `K_P_chunk`).
        p: Parameters (`h`, `shares`, `K`).
        seen: Evidence-scope contexts; updated in place. None = this
            message only.
        special_ids: Ids never scored (EOS, template markers).

    Returns:
        The slot plan.
    """
    toks = as_uint64(tokens, "tokens", TOKEN_BITS)
    if toks.ndim != 1:
        raise ValueError("tokens must be 1-D")
    toks = [int(t) for t in toks]
    special = frozenset(int(i) for i in special_ids)
    seen = set() if seen is None else seen
    h = p.h
    t_a, t_o = p.layer_thresholds
    pos, ctxs, layers, chunk_ids = [], [], [], []
    for t in range(h, len(toks)):
        ctx = tuple(toks[t - h : t])
        if ctx in seen:
            continue
        seen.add(ctx)
        if toks[t] in special or not special.isdisjoint(ctx):
            continue
        z = ctx_seed(keys.K_L, "L", ctx)
        layer = "A" if z < t_a else ("O" if z < t_o else "P")
        pos.append(t)
        ctxs.append(ctx)
        layers.append(layer)
        chunk_ids.append(
            chunk_of(keys.K_P_chunk, ctx, p.K) if layer == "P" else -1
        )
    plan = SlotPlan(
        pos=np.array(pos, dtype=np.int64),
        ctx=np.array(ctxs, dtype=np.int64).reshape(len(pos), h),
        layer=np.array(layers, dtype="<U1"),
        chunk=np.array(chunk_ids, dtype=np.int64),
    )
    for arr in (plan.pos, plan.ctx, plan.layer, plan.chunk):
        arr.setflags(write=False)
    return plan
