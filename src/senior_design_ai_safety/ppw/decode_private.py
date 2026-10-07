"""PPW exact private decoding over an owner DB (spec §7.1-7.5, §7.7).

Works on per-chunk evidence tables only (no keys, PRF or text). A slot's
evidence for chunk value v is its text-only score Y, its negated clipped
LR score -Z, or its weighted match S (larger = more evidence), so a
hypothesis (row, nonce) scores `sum_j T[j, c_j(row, nonce)]` and every
p-value is monotone in that sum (§7.1). Exact top-1 over all `N 2^k_P`
hypotheses is found by brute force (reference) or by the threshold
algorithm (TA; Fagin, Lotem and Naor, arXiv cs/0204046 §4) with one CSR
inverted list per chunk over base chunk values, which serves every nonce
because `c_j(a, nu) = base_j(a) ^ mask_j(nu)` (§3.8). Both break ties to
the lowest (nonce, row): TA stops only when the best seen score is
strictly above `sum_j sorted_j[D]` at the first unseen depth D, so every
maximizer has been seen. Record-confusion competitors are counted
exactly per shared-chunk pattern (§7.4), with one pattern per message
for k-message accumulation (§7.7).

Novel choices: TA processes depths in doubling blocks and falls back to
brute force once it has scored as many hypotheses as the DB holds; the
confusion bound is the per-candidate `sum_S n_S p_{S^c}` (spec E3: an
empirically conservative bound, not a proven level); dual decodes that
authenticate different records in overlapping regions abstain (spec E5).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import StrEnum

import numpy as np

from senior_design_ai_safety.ppw.codeword import RecordIndex
from senior_design_ai_safety.ppw.params import PPWParams
from senior_design_ai_safety.ppw.stats import (
    LR_CLIP,
    log_bonferroni,
    log_gamma_sf_int,
    log_p_lr,
    log_p_match,
    log_union_bound,
)

MAX_TABLE_WIDTH = 16
TA_START_DEPTH = 8
MAX_EXACT_COUNT = 2**53
DECODE_METHODS = ("ta", "bruteforce")
_ROW_BLOCK = 4096


class Statistic(StrEnum):
    """Verifier statistic (§6.1-6.4)."""

    TEXT = "text"
    LR = "lr"
    MATCH = "match"
    DUAL = "dual"

    @property
    def components(self) -> tuple[Statistic, ...]:
        """The table statistics decoded: (LR, MATCH) for DUAL."""
        if self is Statistic.DUAL:
            return (Statistic.LR, Statistic.MATCH)
        return (self,)

    @property
    def c_stat(self) -> int:
        """The statistic multiplicity: 2 for DUAL, else 1."""
        return 2 if self is Statistic.DUAL else 1


class Status(StrEnum):
    """Private verification status (§7.5).

    INVALID is reserved for blind (tournament) decoding naming an address
    outside the DB; DB-constrained PPW decoding never produces it.
    """

    AUTHENTICATED = "authenticated"
    LIKELY = "likely"
    ABSTAIN = "abstain"
    INVALID = "invalid"


@dataclass(frozen=True, eq=False)
class DecodeIndex:
    """Owner DB in the array form exact decoding needs (§3.8, §7.2).

    Attributes:
        base: (K, N) base chunk value of every record, per chunk.
        mask: (n_nonces, K) mask chunk values per nonce.
        order: (K, N) rows sorted by base chunk value, per chunk.
        offsets: (K, 2^width + 1) CSR offsets of each value in `order`.
        width: Chunk width in bits.
        addresses: (N,) record addresses, or None.
    """

    base: np.ndarray
    mask: np.ndarray
    order: np.ndarray
    offsets: np.ndarray
    width: int
    addresses: np.ndarray | None = None

    @property
    def n_records(self) -> int:
        """The number of records N."""
        return int(self.base.shape[1])

    @property
    def n_chunks(self) -> int:
        """The number of chunks K."""
        return int(self.base.shape[0])

    @property
    def n_nonces(self) -> int:
        """The number of nonces 2^k_P."""
        return int(self.mask.shape[0])

    def chunks_of(self, row: int, nonce: int) -> np.ndarray:
        """Return the (K,) codeword chunks of hypothesis (row, nonce)."""
        return self.base[:, row] ^ self.mask[nonce]

    def address_of(self, row: int) -> int | None:
        """Return the address of `row`, or None without addresses."""
        return None if self.addresses is None else int(self.addresses[row])


def index_from_chunks(
    base_chunks: np.ndarray,
    mask_chunks: np.ndarray,
    width: int,
    addresses: np.ndarray | None = None,
) -> DecodeIndex:
    """Build a decode index from chunk arrays.

    Args:
        base_chunks: (N, K) base chunk values in [0, 2^width).
        mask_chunks: (n_nonces, K) mask chunk values; n_nonces is a power
            of two.
        width: Chunk width in bits, at most 16.
        addresses: (N,) record addresses, or None.

    Returns:
        The decode index (read-only arrays).

    Raises:
        ValueError: If shapes or values are inconsistent.
    """
    if not isinstance(width, int) or not 1 <= width <= MAX_TABLE_WIDTH:
        raise ValueError(f"width={width!r} outside [1, {MAX_TABLE_WIDTH}]")
    base = np.asarray(base_chunks)
    mask = np.asarray(mask_chunks)
    for name, arr in (("base_chunks", base), ("mask_chunks", mask)):
        if arr.ndim != 2 or arr.shape[0] == 0 or arr.dtype.kind not in "iu":
            raise ValueError(f"{name} must be a non-empty 2-D integer array")
        if arr.min() < 0 or arr.max() >= 1 << width:
            raise ValueError(f"{name} values outside [0, 2^{width})")
    n_nonces = mask.shape[0]
    if base.shape[1] != mask.shape[1]:
        raise ValueError(f"chunk counts differ: {base.shape} vs {mask.shape}")
    if n_nonces & (n_nonces - 1):
        raise ValueError(f"{n_nonces} nonces is not a power of two")
    base_t = np.ascontiguousarray(base.T, dtype=np.intp)
    order = np.argsort(base_t, axis=1, kind="stable").astype(np.intp)
    offsets = np.zeros((base_t.shape[0], (1 << width) + 1), dtype=np.intp)
    for j, values in enumerate(base_t):
        np.cumsum(np.bincount(values, minlength=1 << width), out=offsets[j, 1:])
    addr = None
    if addresses is not None:
        addr = np.asarray(addresses).copy()
        if addr.shape != (base.shape[0],):
            raise ValueError("addresses must have one entry per record")
        addr.setflags(write=False)
    mask_c = np.ascontiguousarray(mask, dtype=np.intp)
    for arr in (base_t, mask_c, order, offsets):
        arr.setflags(write=False)
    return DecodeIndex(base_t, mask_c, order, offsets, width, addr)


def decode_index(idx: RecordIndex, p: PPWParams) -> DecodeIndex:
    """Build the decode index of a record index under parameters `p`.

    Args:
        idx: Owner record index (`codeword.build_index`).
        p: Parameters; `K`, `width` and `k_P` must match `idx`.

    Returns:
        The decode index.

    Raises:
        ValueError: If `idx` was built with other parameters.
    """
    if idx.width != p.width or idx.base_chunks.shape[1] != p.K:
        raise ValueError(
            f"index chunking {idx.base_chunks.shape[1]}x{idx.width} != "
            f"params {p.K}x{p.width}"
        )
    if idx.mask_chunks.shape[0] != 2**p.k_P:
        raise ValueError(
            f"index has {idx.mask_chunks.shape[0]} nonces, params 2^{p.k_P}"
        )
    return index_from_chunks(
        idx.base_chunks, idx.mask_chunks, p.width, idx.addresses
    )


@dataclass(frozen=True, eq=False)
class ChunkTables:
    """Private evidence of a set of slots over all chunk values (§7.1).

    `rows[i, v]` is slot i's evidence for value v of its chunk (Y, -Z or
    S); `T[j]` sums the rows of the chunk-j slots in slot order.

    Attributes:
        statistic: TEXT, LR or MATCH.
        chunk: (n,) chunk index of each slot.
        rows: (n, 2^w) per-slot evidence per chunk value.
        n_chunks: Number of chunks K.
        slots: (n,) evidence slot indices; default 0..n-1.
        a: (n,) LR coefficients (LR only).
        pi: (n,) null match probabilities (MATCH only).
        w: (n,) match weights (MATCH only).
        T: (K, 2^w) per-chunk sums.
    """

    statistic: Statistic
    chunk: np.ndarray
    rows: np.ndarray
    n_chunks: int
    slots: np.ndarray | None = None
    a: np.ndarray | None = None
    pi: np.ndarray | None = None
    w: np.ndarray | None = None
    T: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        stat = Statistic(self.statistic)
        if stat is Statistic.DUAL:
            raise ValueError("tables hold one statistic; decode DUAL per part")
        chunk = np.asarray(self.chunk, dtype=np.int64)
        rows = np.asarray(self.rows, dtype=np.float64)
        n = chunk.size
        if chunk.ndim != 1 or rows.ndim != 2 or rows.shape[0] != n:
            raise ValueError(f"shapes chunk={chunk.shape} rows={rows.shape}")
        size = rows.shape[1]
        if size < 2 or size & (size - 1) or size > 1 << MAX_TABLE_WIDTH:
            raise ValueError(f"table width {size} is not 2^w, 1 <= w <= 16")
        if n and (chunk.min() < 0 or chunk.max() >= self.n_chunks):
            raise ValueError("chunk index out of range")
        if not np.isfinite(rows).all():
            raise ValueError("rows must be finite")
        slots = np.arange(n) if self.slots is None else self.slots
        slots = np.asarray(slots, dtype=np.int64)
        if slots.shape != (n,):
            raise ValueError("slots must have one entry per row")
        need = {
            Statistic.TEXT: (),
            Statistic.LR: ("a",),
            Statistic.MATCH: ("pi", "w"),
        }[stat]
        for name in ("a", "pi", "w"):
            v = getattr(self, name)
            if (v is not None) != (name in need):
                verb = "need" if name in need else "take no"
                raise ValueError(f"{stat} tables {verb} {name}")
            if v is not None:
                arr = np.asarray(v, dtype=np.float64)
                if arr.shape != (n,):
                    raise ValueError(f"{name} must have shape ({n},)")
                arr.setflags(write=False)
                object.__setattr__(self, name, arr)
        T = np.zeros((self.n_chunks, size))
        for j in range(self.n_chunks):
            sel = chunk == j
            if sel.any():
                T[j] = rows[sel].sum(axis=0)
        for arr in (chunk, rows, slots, T):
            arr.setflags(write=False)
        object.__setattr__(self, "statistic", stat)
        object.__setattr__(self, "chunk", chunk)
        object.__setattr__(self, "rows", rows)
        object.__setattr__(self, "slots", slots)
        object.__setattr__(self, "T", T)

    @property
    def n_slots(self) -> int:
        """The number of slots."""
        return int(self.chunk.size)

    def subset(self, keep: np.ndarray) -> ChunkTables:
        """Return the tables of the slots where `keep` is True."""
        keep = np.asarray(keep, dtype=bool)
        if keep.shape != (self.n_slots,):
            raise ValueError("keep must be a mask over the slots")
        opt = {
            name: None
            if getattr(self, name) is None
            else getattr(self, name)[keep]
            for name in ("a", "pi", "w")
        }
        return ChunkTables(
            self.statistic,
            self.chunk[keep],
            self.rows[keep],
            self.n_chunks,
            self.slots[keep],
            **opt,
        )


def null_log_p(
    statistic: Statistic,
    e: float,
    n: int,
    a: np.ndarray | None = None,
    pi: np.ndarray | None = None,
    w: np.ndarray | None = None,
    B: float = LR_CLIP,
) -> float:
    """Return the null log p of summed evidence `e` on n tested slots (§6).

    Args:
        statistic: TEXT (Gamma tail of Y), LR (Chernoff on Z = -e) or
            MATCH (Chernoff on S).
        e: Summed evidence: Y, -Z or S.
        n: Number of tested slots.
        a: (n,) LR coefficients (LR).
        pi: (n,) null match probabilities (MATCH).
        w: (n,) match weights (MATCH).
        B: LR clip level.

    Returns:
        log p in [-inf, 0]; 0 for no slots.
    """
    statistic = Statistic(statistic)
    if statistic is Statistic.TEXT:
        return log_gamma_sf_int(e, n)
    if statistic is Statistic.LR:
        if a is None or a.size != n:
            raise ValueError("LR needs one a_t per slot")
        return log_p_lr(-e, a, B)
    if statistic is Statistic.MATCH:
        if pi is None or w is None or pi.size != n or w.size != n:
            raise ValueError("MATCH needs one (pi_t, w_t) per slot")
        return log_p_match(e, pi, w)
    raise ValueError("DUAL has no single null; combine LR and MATCH")


def log_p_null(
    parts: Sequence[tuple[ChunkTables, np.ndarray]], e: float, B: float
) -> float:
    """Return the null log p of evidence `e` on a union of table slots.

    Args:
        parts: (tables, slot mask) pairs of one statistic; the tested
            slots are the union of the masked slots.
        e: Summed evidence of the tested slots (Y, -Z or S).
        B: LR clip level.

    Returns:
        log p in [-inf, 0] (0 for an empty slot set).
    """
    stat = parts[0][0].statistic
    if any(t.statistic is not stat for t, _ in parts):
        raise ValueError("parts mix statistics")
    n = sum(int(np.count_nonzero(m)) for _, m in parts)

    def cat(name: str) -> np.ndarray | None:
        if getattr(parts[0][0], name) is None:
            return None
        return np.concatenate([getattr(t, name)[m] for t, m in parts])

    return null_log_p(stat, e, n, cat("a"), cat("pi"), cat("w"), B)


@dataclass(frozen=True)
class Hypothesis:
    """A decoded address-nonce hypothesis.

    Attributes:
        score: `sum_j T[j, c_j]`.
        nonce: Nonce index.
        row: Record row in the DB.
    """

    score: float
    nonce: int
    row: int


def _check_tables(tables: np.ndarray, dix: DecodeIndex) -> np.ndarray:
    T = np.asarray(tables, dtype=np.float64)
    if T.shape != (dix.n_chunks, 1 << dix.width):
        raise ValueError(f"tables {T.shape} != ({dix.n_chunks}, 2^{dix.width})")
    if not np.isfinite(T).all():
        raise ValueError("tables must be finite")
    return T


def hypothesis_scores(
    tables: np.ndarray, dix: DecodeIndex, rows: np.ndarray, nonces: np.ndarray
) -> np.ndarray:
    """Return `T[0, c_0] + T[1, c_1] + ...` (left to right) per hypothesis.

    Args:
        tables: (K, 2^w) per-chunk tables.
        dix: Decode index.
        rows: Record rows, broadcast against `nonces`.
        nonces: Nonce indices.

    Returns:
        float64 scores of the broadcast shape.
    """
    s = tables[0][dix.base[0][rows] ^ dix.mask[nonces, 0]]
    for j in range(1, dix.n_chunks):
        s = s + tables[j][dix.base[j][rows] ^ dix.mask[nonces, j]]
    return s


def nonce_scores(tables: np.ndarray, dix: DecodeIndex, row: int) -> np.ndarray:
    """Return the scores of record `row` under every nonce."""
    T = _check_tables(tables, dix)
    nonces = np.arange(dix.n_nonces)
    return hypothesis_scores(T, dix, np.full(nonces.size, row), nonces)


def decode_bruteforce(tables: np.ndarray, dix: DecodeIndex) -> Hypothesis:
    """Return the best hypothesis by scoring all `N n_nonces` of them.

    Ties go to the lowest nonce, then the lowest row.

    Args:
        tables: (K, 2^w) per-chunk tables.
        dix: Decode index.

    Returns:
        The maximizing hypothesis.
    """
    T = _check_tables(tables, dix)
    best = Hypothesis(-math.inf, 0, 0)
    for nu in range(dix.n_nonces):
        s = T[0][dix.base[0] ^ dix.mask[nu, 0]]
        for j in range(1, dix.n_chunks):
            s = s + T[j][dix.base[j] ^ dix.mask[nu, j]]
        i = int(np.argmax(s))
        if s[i] > best.score:
            best = Hypothesis(float(s[i]), nu, i)
    return best


def _gather(
    order: np.ndarray, offsets: np.ndarray, targets: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return CSR rows with value in `targets` and each row's target index."""
    starts = offsets[targets]
    counts = offsets[targets + 1] - starts
    owner = np.repeat(np.arange(targets.size), counts)
    first = np.cumsum(counts) - counts
    pos = starts[owner] + (np.arange(owner.size) - first[owner])
    return order[pos], owner


def decode_ta(
    tables: np.ndarray, dix: DecodeIndex, start_depth: int = TA_START_DEPTH
) -> Hypothesis:
    """Return the best hypothesis with the threshold algorithm (§7.2).

    Sorted access goes down each chunk's value list in doubling depth
    blocks; every hypothesis holding a visited value is scored through
    the inverted lists. After depth D, unseen hypotheses score at most
    `sum_j sorted_j[D]`; the search stops once the best seen score is
    strictly above it, and falls back to brute force once it has scored
    `N n_nonces` hypotheses. Same result and tie rule as
    `decode_bruteforce`.

    Args:
        tables: (K, 2^w) per-chunk tables.
        dix: Decode index.
        start_depth: First depth block.

    Returns:
        The maximizing hypothesis.
    """
    T = _check_tables(tables, dix)
    if start_depth < 1:
        raise ValueError("start_depth must be >= 1")
    K, size = T.shape
    n_nonces, n_rec = dix.n_nonces, dix.n_records
    order = np.argsort(-T, axis=1, kind="stable")
    ranked = np.take_along_axis(T, order, axis=1)
    nonce_ids = np.arange(n_nonces)
    best_score, best_key = -math.inf, -1
    scored = 0
    d0, step = 0, start_depth
    while True:
        d1 = min(size, d0 + step)
        nus = np.tile(nonce_ids, d1 - d0)
        for j in range(K):
            targets = (order[j, d0:d1, None] ^ dix.mask[None, :, j]).ravel()
            rows, owner = _gather(dix.order[j], dix.offsets[j], targets)
            if not rows.size:
                continue
            nu = nus[owner]
            s = hypothesis_scores(T, dix, rows, nu)
            scored += rows.size
            top = s.max()
            if top >= best_score:
                key = int((nu * n_rec + rows)[s == top].min())
                if top > best_score or key < best_key:
                    best_score, best_key = float(top), key
        if d1 == size:
            break
        tau = ranked[0, d1]
        for j in range(1, K):
            tau = tau + ranked[j, d1]
        if best_score > tau:
            break
        if scored >= n_rec * n_nonces:
            return decode_bruteforce(T, dix)
        d0, step = d1, 2 * step
    return Hypothesis(best_score, best_key // n_rec, best_key % n_rec)


def decode(
    tables: np.ndarray, dix: DecodeIndex, method: str = "ta"
) -> Hypothesis:
    """Return the exact best hypothesis with TA or brute force."""
    if method == "ta":
        return decode_ta(tables, dix)
    if method == "bruteforce":
        return decode_bruteforce(tables, dix)
    raise ValueError(f"method={method!r} not in {DECODE_METHODS}")


def _share_hits(
    chunks: np.ndarray, row: int, dix: DecodeIndex
) -> tuple[np.ndarray, np.ndarray]:
    """Return rows and shared-chunk masks of (row', nonce') sharing a chunk."""
    n_nonces = dix.n_nonces
    keys, bits = [], []
    for j in range(dix.n_chunks):
        targets = int(chunks[j]) ^ dix.mask[:, j]
        rows, nonce = _gather(dix.order[j], dix.offsets[j], targets)
        keys.append(rows * n_nonces + nonce)
        bits.append(np.full(rows.size, 1 << j, dtype=np.int64))
    key = np.concatenate(keys)
    bit = np.concatenate(bits)
    keep = key // n_nonces != row
    uniq, inv = np.unique(key[keep], return_inverse=True)
    masks = np.zeros(uniq.size, dtype=np.int64)
    np.bitwise_or.at(masks, inv, bit[keep])
    return uniq // n_nonces, masks


def _contract(ms: list[np.ndarray]) -> np.ndarray:
    """Return sum_r prod_i ms[i][r, S_i] for every pattern (S_1..S_k)."""
    n_rows, n_pat = ms[0].shape
    if len(ms) == 1:
        return ms[0].sum(axis=0)
    out = np.zeros((n_pat ** (len(ms) - 1), n_pat))
    for start in range(0, n_rows, _ROW_BLOCK):
        acc = ms[0][start : start + _ROW_BLOCK].astype(np.float64)
        for m in ms[1:-1]:
            blk = m[start : start + _ROW_BLOCK]
            acc = (acc[:, :, None] * blk[:, None, :]).reshape(acc.shape[0], -1)
        out += acc.T @ ms[-1][start : start + _ROW_BLOCK].astype(np.float64)
    return np.rint(out).astype(np.int64).reshape((n_pat,) * len(ms))


def pattern_counts(
    codewords: np.ndarray, row: int, dix: DecodeIndex
) -> np.ndarray:
    """Count competitors by their shared-chunk pattern in each message (§7.4).

    A competitor is any `(row', nonce'_1, .., nonce'_k)` with
    row' != row; its pattern is `(S_1, .., S_k)` with
    `S_i = {j : c_j(row', nonce'_i) = codewords[i, j]}` as a bitmask.
    Hits come from K inverted-list scans per message; records never hit
    share nothing under any nonce.

    Args:
        codewords: (k, K) chunk values of the candidate in each message.
        row: Candidate record row.
        dix: Decode index.

    Returns:
        int64 counts of shape `(2^K,) * k`, summing to
        `(N - 1) n_nonces^k`.

    Raises:
        ValueError: If shapes are wrong, `row` is out of range, or the
            counts could exceed 2^53.
    """
    cw = np.asarray(codewords, dtype=np.int64)
    if cw.ndim != 2 or cw.shape[1] != dix.n_chunks or cw.shape[0] < 1:
        raise ValueError(f"codewords must be (k, {dix.n_chunks})")
    if not 0 <= row < dix.n_records:
        raise ValueError(f"row={row} outside the DB")
    k, n_pat = cw.shape[0], 1 << dix.n_chunks
    if dix.n_records * dix.n_nonces**k >= MAX_EXACT_COUNT:
        raise ValueError("competitor counts would exceed 2^53")
    hits = [_share_hits(c, row, dix) for c in cw]
    hit_rows = np.unique(np.concatenate([r for r, _ in hits]))
    ms = []
    for rows, masks in hits:
        m = np.zeros((hit_rows.size, n_pat), dtype=np.int64)
        np.add.at(m, (np.searchsorted(hit_rows, rows), masks), 1)
        m[:, 0] = dix.n_nonces - m.sum(axis=1)
        ms.append(m)
    counts = _contract(ms)
    untouched = dix.n_records - 1 - hit_rows.size
    counts[(0,) * k] += untouched * dix.n_nonces**k
    return counts


def subset_counts(chunks: np.ndarray, row: int, dix: DecodeIndex) -> np.ndarray:
    """Return n_S for every chunk subset S (bitmask index) (§7.4).

    `n_S = #{(row', nonce') : row' != row, S(c, c(row', nonce')) = S}`.

    Args:
        chunks: (K,) candidate codeword chunks.
        row: Candidate record row.
        dix: Decode index.

    Returns:
        int64 counts of shape (2^K,), summing to `(N - 1) n_nonces`.
    """
    return pattern_counts(np.asarray(chunks)[None, :], row, dix)


@dataclass(frozen=True)
class PrivateDecode:
    """One private decode of a region under one statistic (§7.3-7.5).

    Bounds exclude the region weight; compare `log_weight + log_b_*`
    with the levels.

    Attributes:
        statistic: Table statistic (TEXT, LR or MATCH).
        window: Scored-position window (start, end); None = whole.
        n_slots: Private slots tested.
        row: Decoded record row; None without slots.
        address: Decoded record address, if the index has addresses.
        nonces: Decoded nonce per message.
        log_p: Null log p of the decoded hypothesis.
        log_b_fa: log B_FA = log min(1, C_stat N n_nonces^k p).
        log_b_conf: log B_conf = log min(1, C_stat sum n_S p_{S^c}).
        log_weight: log of the region weight (scan) or 0.
        counts: Competitor counts per pattern, flattened (C order).
    """

    statistic: Statistic
    window: tuple[int, int] | None
    n_slots: int
    row: int | None
    address: int | None
    nonces: tuple[int, ...]
    log_p: float
    log_b_fa: float
    log_b_conf: float
    log_weight: float = 0.0
    counts: tuple[int, ...] = ()


def private_decode(
    tables: Sequence[ChunkTables],
    dix: DecodeIndex,
    c_stat: int = 1,
    *,
    row: int | None = None,
    window: tuple[int, int] | None = None,
    log_weight: float = 0.0,
    method: str = "ta",
    B: float = LR_CLIP,
) -> PrivateDecode:
    """Decode a hypothesis and compute both private bounds (§7.3-7.4, §7.7).

    With one table set and `row=None`, decodes the exact best (row,
    nonce). With `row` given, takes each message's best nonce for that
    record (the k-message joint test, separable per message).

    Args:
        tables: One `ChunkTables` per message, same statistic.
        dix: Decode index.
        c_stat: Statistic multiplicity (2 for dual).
        row: Candidate record row for the joint test; None = decode.
        window: Region recorded on the result.
        log_weight: Region weight recorded on the result.
        method: 'ta' or 'bruteforce'.
        B: LR clip level.

    Returns:
        The decode with `log B_FA` and `log B_conf`.

    Raises:
        ValueError: If the tables disagree with each other or `dix`, or
            several messages are decoded without a `row`.
    """
    if not tables:
        raise ValueError("no tables")
    stat = tables[0].statistic
    for t in tables:
        if t.statistic is not stat or t.n_chunks != dix.n_chunks:
            raise ValueError("tables disagree on statistic or chunk count")
    if row is None and len(tables) != 1:
        raise ValueError("decode one message at a time; pass row to join")
    if c_stat not in (1, 2):
        raise ValueError(f"c_stat={c_stat} must be 1 or 2")
    n = sum(t.n_slots for t in tables)
    if n == 0:
        return PrivateDecode(
            stat, window, 0, None, None, (), 0.0, 0.0, 0.0, log_weight
        )
    if row is None:
        hyp = decode(tables[0].T, dix, method)
        row, nonces, scores = hyp.row, (hyp.nonce,), [hyp.score]
    else:
        if not 0 <= row < dix.n_records:
            raise ValueError(f"row={row} outside the DB")
        nonces, scores = [], []
        for t in tables:
            s = nonce_scores(t.T, dix, row)
            nu = int(np.argmax(s))
            nonces.append(nu)
            scores.append(float(s[nu]))
        nonces = tuple(nonces)
    full = [(t, np.ones(t.n_slots, dtype=bool)) for t in tables]
    log_p = log_p_null(full, float(sum(scores)), B)
    k = len(tables)
    log_b_fa = log_bonferroni(log_p, c_stat * dix.n_records * dix.n_nonces**k)
    cws = np.stack([dix.chunks_of(row, nu) for nu in nonces])
    counts = pattern_counts(cws, row, dix)
    log_b_conf = _confusion(tables, cws, counts, c_stat, B)
    return PrivateDecode(
        statistic=stat,
        window=window,
        n_slots=n,
        row=row,
        address=dix.address_of(row),
        nonces=nonces,
        log_p=log_p,
        log_b_fa=log_b_fa,
        log_b_conf=log_b_conf,
        log_weight=log_weight,
        counts=tuple(int(c) for c in counts.ravel()),
    )


def _confusion(
    tables: Sequence[ChunkTables],
    cws: np.ndarray,
    counts: np.ndarray,
    c_stat: int,
    B: float,
) -> float:
    """Return log min(1, C_stat sum n_pat p_{pat^c}); 0 on a full share."""
    K = cws.shape[1]
    n_pat = 1 << K
    full = (n_pat - 1,) * len(tables)
    if counts[full] > 0:
        return 0.0
    rest_e, rest_mask = [], []
    for t, c in zip(tables, cws, strict=True):
        es, masks = [], []
        for s in range(n_pat):
            rest = [j for j in range(K) if not s >> j & 1]
            e = 0.0
            if rest:
                e = t.T[rest[0], c[rest[0]]]
                for j in rest[1:]:
                    e = e + t.T[j, c[j]]
            es.append(float(e))
            masks.append(np.isin(t.chunk, rest))
        rest_e.append(es)
        rest_mask.append(masks)
    lps, ns = [], []
    for pat in np.argwhere(counts > 0):
        pat = tuple(int(s) for s in pat)
        e = sum(rest_e[i][s] for i, s in enumerate(pat))
        parts = [
            (t, rest_mask[i][s])
            for i, (t, s) in enumerate(zip(tables, pat, strict=True))
        ]
        lps.append(log_p_null(parts, e, B))
        ns.append(float(counts[pat]))
    return log_bonferroni(log_union_bound(np.array(lps), np.array(ns)), c_stat)


def _overlap(a: tuple[int, int] | None, b: tuple[int, int] | None) -> bool:
    if a is None or b is None:
        return True
    return a[0] < b[1] and b[0] < a[1]


def private_status(
    decodes: Sequence[PrivateDecode], p: PPWParams
) -> tuple[Status, int | None, bool]:
    """Return the private status of a set of region decodes (§7.5).

    AUTHENTICATED if some decode has weighted B_FA <= alpha_FA and
    weighted B_conf <= alpha_conf (same region), unless two such decodes
    name different records in overlapping regions (ABSTAIN; spec E5);
    else LIKELY if the smallest weighted B_FA is <= alpha_likely; else
    ABSTAIN.

    Args:
        decodes: Candidate decodes (regions x statistics).
        p: Parameters (levels).

    Returns:
        (status, index of the deciding decode or None, conflict flag);
        the index points to the best weighted B_FA among the
        authenticated decodes, or overall otherwise.
    """
    l_fa, l_conf = math.log(p.alpha_FA), math.log(p.alpha_conf)
    live = [i for i, d in enumerate(decodes) if d.row is not None]
    if not live:
        return Status.ABSTAIN, None, False

    def fa(i: int) -> tuple[float, int]:
        d = decodes[i]
        return d.log_weight + d.log_b_fa, i

    auth = [
        i
        for i in live
        if fa(i)[0] <= l_fa
        and decodes[i].log_weight + decodes[i].log_b_conf <= l_conf
    ]
    for x in auth:
        for y in auth:
            dx, dy = decodes[x], decodes[y]
            if dx.row != dy.row and _overlap(dx.window, dy.window):
                return Status.ABSTAIN, None, True
    if auth:
        return Status.AUTHENTICATED, min(auth, key=fa), False
    best = min(live, key=fa)
    if fa(best)[0] <= math.log(p.alpha_likely):
        return Status.LIKELY, best, False
    return Status.ABSTAIN, best, False
