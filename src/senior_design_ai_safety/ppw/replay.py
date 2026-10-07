"""PPW replay regime: recorded bank, relabeled draws, splices, token edits.

Replay draws each position's next-token distribution i.i.d. with
replacement from a recorded bank (`main_9_29.tex` L144; experiments notes
§5.1; plan R1). A position's candidates are the bank row's stored top-k
entries plus one tail pseudo-token carrying the remaining mass (always the
last entry of a block, possibly with mass 0), relabeled with fresh distinct
ids in [0, 2^31) per (message, position). Watermarked writers run the
stage-1 sampler (`sampler.sample_step`: first-h skip, first-occurrence
dedup, race on the relabeled ids); plain writers draw from p. In replay
p_hat := the recorded p (§5.1.5).

[novel] Draw order on the message RNG: rows, nonces, a seed for the plain
draws, then per-position ids, so rows and relabelings do not depend on race
outcomes (paired designs, E01/E02). Segments of one writer in a splice share
its nonces (one message interrupted by other text; tab:splice Owner 75 +
human 60 + owner 75 reaches .95 whole-text recovery, which needs one
codeword [inference]). Token edits follow §5.1.6 with `edits.edit_count`
rounding. An optional `entropy_floor` sees the tail-merged entropy of a
block, which is at most the row's recorded entropy.
"""

from __future__ import annotations

from collections.abc import Collection, Sequence
from dataclasses import dataclass
from enum import IntEnum

import numpy as np
from scipy.special import xlogy

from senior_design_ai_safety.ppw.edits import edit_count
from senior_design_ai_safety.ppw.keys import KeyRing
from senior_design_ai_safety.ppw.params import PPWParams
from senior_design_ai_safety.ppw.sampler import (
    PLAIN,
    plain_index,
    sample_step,
    start_message,
)
from senior_design_ai_safety.ppw.slots import LAYERS
from senior_design_ai_safety.ppw.stats import MATCH_TOP, top_candidates

ID_SPACE = 2**31
SUM_TOL = 1e-9
STAT_TOL = 1e-6
EDIT_LABEL = "edit"
_BLOCK_ROWS = 1024
_SUB, _INS, _DEL = 0, 1, 2


class EditKind(IntEnum):
    """How a replay token arose."""

    ORIGINAL = 0
    SUBSTITUTED = 1
    INSERTED = 2


def _readonly(a: np.ndarray) -> np.ndarray:
    v = a.view()
    v.setflags(write=False)
    return v


def _floats(x: object, name: str, n: int) -> np.ndarray:
    a = np.asarray(x)
    if a.dtype != np.float64 or a.shape != (n,):
        raise ValueError(f"{name} must be float64 of shape ({n},)")
    if not np.isfinite(a).all():
        raise ValueError(f"{name} must be finite")
    return a


def _ints(x: object, name: str, n: int) -> np.ndarray:
    a = np.asarray(x)
    if a.dtype.kind not in "iu" or a.shape != (n,):
        raise ValueError(f"{name} must be integer of shape ({n},)")
    if n and a.min() < 0:
        raise ValueError(f"{name} must be >= 0")
    return a.astype(np.int64, copy=False)


@dataclass(frozen=True, eq=False)
class ReplayBank:
    """Recorded next-token distributions, one row per bank position.

    Rows hold the top-k entries of the full distribution (any order) and
    the tail mass outside them. Validation (row blocks, no full-size
    temporaries): entries in [0, 1], zero beyond `count`, positive stored
    mass, `|sum(top) + tail - 1| <= 1e-9 + u` with u the unit roundoff of
    `probs` (2^-24 for float32 storage), `sum_p2` within
    [sum top^2, sum top^2 + tail^2] and `entropy` >= the entropy with the
    tail merged into one token (both +-1e-6).

    Attributes:
        probs: (N, k) float32 or float64 stored probabilities (memmap OK).
        tail: (N,) float64 mass outside the stored entries.
        entropy: (N,) float64 entropy of the full distribution (nats).
        sum_p2: (N,) float64 `sum_x p(x)^2` of the full distribution.
        content_class: (N,) str content class of the row's prompt.
        prompt_index: (N,) int64 prompt index.
        step: (N,) int64 generation step within its sample.
        count: (N,) int64 stored entries per row in [1, k]; None = k.
    """

    probs: np.ndarray
    tail: np.ndarray
    entropy: np.ndarray
    sum_p2: np.ndarray
    content_class: np.ndarray
    prompt_index: np.ndarray
    step: np.ndarray
    count: np.ndarray | None = None

    def __post_init__(self) -> None:
        probs = np.asarray(self.probs)
        if probs.dtype not in (np.float32, np.float64) or probs.ndim != 2:
            raise ValueError("probs must be a 2-D float32/float64 array")
        n, k = probs.shape
        if n == 0 or k == 0:
            raise ValueError("bank must have rows and stored entries")
        count = (
            np.full(n, k, dtype=np.int64)
            if self.count is None
            else _ints(self.count, "count", n)
        )
        if count.min() < 1 or count.max() > k:
            raise ValueError(f"count must lie in [1, {k}]")
        tail = _floats(self.tail, "tail", n)
        if (tail < 0).any() or (tail > 1).any():
            raise ValueError("tail must lie in [0, 1]")
        ent = _floats(self.entropy, "entropy", n)
        sp2 = _floats(self.sum_p2, "sum_p2", n)
        cls = np.asarray(self.content_class)
        if cls.dtype.kind != "U" or cls.shape != (n,) or (cls == "").any():
            raise ValueError(f"content_class must be ({n},) non-empty str")
        arrays = {
            "probs": probs,
            "tail": tail,
            "entropy": ent,
            "sum_p2": sp2,
            "content_class": cls,
            "prompt_index": _ints(self.prompt_index, "prompt_index", n),
            "step": _ints(self.step, "step", n),
            "count": count,
        }
        tol = SUM_TOL + float(np.finfo(probs.dtype).eps) / 2
        for lo in range(0, n, _BLOCK_ROWS):
            hi = min(lo + _BLOCK_ROWS, n)
            self._check_rows(
                lo,
                probs[lo:hi].astype(np.float64),
                count[lo:hi],
                tail[lo:hi],
                ent[lo:hi],
                sp2[lo:hi],
                tol,
            )
        for name, arr in arrays.items():
            object.__setattr__(self, name, _readonly(arr))

    @staticmethod
    def _check_rows(
        lo: int,
        blk: np.ndarray,
        count: np.ndarray,
        tail: np.ndarray,
        ent: np.ndarray,
        sp2: np.ndarray,
        tol: float,
    ) -> None:
        def fail(mask: np.ndarray, what: str) -> None:
            if mask.any():
                row = lo + int(np.flatnonzero(mask)[0])
                raise ValueError(f"bank row {row}: {what}")

        fail(~np.isfinite(blk).all(axis=1), "non-finite probabilities")
        fail(((blk < 0) | (blk > 1)).any(axis=1), "probability outside [0,1]")
        pad = np.arange(blk.shape[1]) >= count[:, None]
        fail((pad & (blk != 0)).any(axis=1), "nonzero entry beyond count")
        top = blk.sum(axis=1)
        fail(top <= 0, "no stored mass")
        fail(np.abs(top + tail - 1.0) > tol, "top + tail does not sum to 1")
        p2 = np.einsum("ij,ij->i", blk, blk)
        fail(
            (sp2 < p2 - STAT_TOL) | (sp2 > p2 + tail * tail + STAT_TOL),
            "sum_p2 outside [sum top^2, sum top^2 + tail^2]",
        )
        coarse = -xlogy(blk, blk).sum(axis=1) - xlogy(tail, tail)
        fail(ent < coarse - STAT_TOL, "entropy below the tail-merged entropy")

    @property
    def n_rows(self) -> int:
        """The number of bank rows."""
        return int(self.probs.shape[0])

    def row_probs(self, row: int) -> np.ndarray:
        """Return a row's candidate distribution (tail pseudo-token last).

        Args:
            row: Bank row.

        Returns:
            (count + 1,) float64 probabilities renormalized to sum to 1.
        """
        if not 0 <= int(row) < self.n_rows:
            raise ValueError(f"row {row} outside [0, {self.n_rows})")
        c = int(self.count[row])
        p = np.empty(c + 1, dtype=np.float64)
        p[:c] = self.probs[row, :c]
        p[c] = self.tail[row]
        return p / p.sum()

    def select_classes(self, classes: Collection[str]) -> ReplayBank:
        """Return the sub-bank of rows whose content class is in `classes`.

        Args:
            classes: Content classes; each must occur in the bank.

        Returns:
            A new bank holding copies of those rows.
        """
        want = sorted(set(classes))
        missing = set(want) - set(np.unique(self.content_class).tolist())
        if not want or missing:
            raise ValueError(f"classes {want} empty or missing {missing}")
        rows = np.flatnonzero(np.isin(self.content_class, want))
        return ReplayBank(
            probs=self.probs[rows],
            tail=self.tail[rows],
            entropy=self.entropy[rows],
            sum_p2=self.sum_p2[rows],
            content_class=self.content_class[rows],
            prompt_index=self.prompt_index[rows],
            step=self.step[rows],
            count=self.count[rows],
        )


def relabel_ids(rng: np.random.Generator, k: int) -> np.ndarray:
    """Return k distinct ids drawn uniformly from [0, 2^31), random order.

    `Generator.choice(..., replace=False)` with k << 2^31 uses a hash set
    (O(k)): 265 us for k = 4097 on NumPy 2.3.5, against 407 us for
    `integers` plus redraw of duplicates.

    Args:
        rng: Random generator.
        k: Number of ids.

    Returns:
        (k,) int64 ids.
    """
    if not 1 <= k <= ID_SPACE:
        raise ValueError(f"k={k} outside [1, 2^31]")
    ids = rng.choice(ID_SPACE, size=k, replace=False)
    return ids.astype(np.int64, copy=False)


@dataclass(frozen=True)
class Writer:
    """A replay text source (experiments notes §5.1.7).

    Attributes:
        label: Ground-truth source label ('owner', 'colleague', ...).
        keys: Sender key ring; None writes plain (unwatermarked) draws.
        address: Sender record address (0 for plain writers).
        org_payload: Org-token payload (token-mode key rings only).
    """

    label: str
    keys: KeyRing | None = None
    address: int = 0
    org_payload: int | None = None

    def __post_init__(self) -> None:
        if not self.label or self.label == EDIT_LABEL:
            raise ValueError(f"label {self.label!r} is empty or reserved")
        if self.keys is None and (self.address or self.org_payload is not None):
            raise ValueError("plain writers take no address or payload")

    @property
    def watermarked(self) -> bool:
        """Whether the writer runs the PPW sampler."""
        return self.keys is not None


@dataclass(frozen=True)
class Segment:
    """One independently generated part of a replay text.

    Attributes:
        label: Writer label.
        n: Tokens drawn for the segment.
        address: Writer record address; None for plain writers.
        nu_P: Private nonce; None for plain writers.
        nu_O: Org nonce; None for plain writers.
    """

    label: str
    n: int
    address: int | None = None
    nu_P: int | None = None
    nu_O: int | None = None


@dataclass(frozen=True, eq=False)
class ReplayText:
    """A replay token sequence with its per-position candidate blocks.

    Block t holds `ids[ptr[t]:ptr[t+1]]` (distinct) and their probabilities
    (summing to 1; the last entry of a bank block is the tail pseudo-token).
    The observed token of position t is entry `obs[t]` of its block.

    Attributes:
        ptr: (n+1,) int64 block offsets.
        ids: (M,) int64 candidate ids in [0, 2^31).
        probs: (M,) float64 candidate probabilities.
        obs: (n,) int64 observed entry within each block.
        source: (n,) int64 segment of each token; -1 = introduced by an
            edit.
        layer: (n,) '<U1' race layer the writer used; '' = plain draw.
        edit: (n,) int8 `EditKind` codes.
        segments: Segments in text order (before edits).
    """

    ptr: np.ndarray
    ids: np.ndarray
    probs: np.ndarray
    obs: np.ndarray
    source: np.ndarray
    layer: np.ndarray
    edit: np.ndarray
    segments: tuple[Segment, ...]

    def __post_init__(self) -> None:
        ptr = np.asarray(self.ptr, dtype=np.int64)
        n = ptr.size - 1
        ids = np.asarray(self.ids, dtype=np.int64)
        probs = np.asarray(self.probs, dtype=np.float64)
        sizes = np.diff(ptr)
        if n < 0 or ptr[0] != 0 or (sizes < 1).any() or ptr[-1] != ids.size:
            raise ValueError("ptr must start at 0 and delimit non-empty blocks")
        if (
            probs.shape != ids.shape
            or (ids < 0).any()
            or (ids >= ID_SPACE).any()
        ):
            raise ValueError("ids must be in [0, 2^31) with one prob each")
        if not np.isfinite(probs).all() or (probs < 0).any():
            raise ValueError("probs must be finite and >= 0")
        if n and (np.abs(np.add.reduceat(probs, ptr[:-1]) - 1) > SUM_TOL).any():
            raise ValueError("block probabilities must sum to 1")
        obs = np.asarray(self.obs, dtype=np.int64)
        source = np.asarray(self.source, dtype=np.int64)
        layer = np.asarray(self.layer, dtype="<U1")
        edit = np.asarray(self.edit, dtype=np.int8)
        for name, a in (
            ("obs", obs),
            ("source", source),
            ("layer", layer),
            ("edit", edit),
        ):
            if a.shape != (n,):
                raise ValueError(f"{name} must have shape ({n},)")
        if ((obs < 0) | (obs >= sizes)).any():
            raise ValueError("obs must index into its block")
        segs = tuple(self.segments)
        if ((source < -1) | (source >= len(segs))).any():
            raise ValueError("source must be a segment index or -1")
        if not np.isin(layer, (PLAIN, *LAYERS)).all():
            raise ValueError(f"layer must be in {(PLAIN, *LAYERS)}")
        if not np.isin(edit, [int(e) for e in EditKind]).all():
            raise ValueError("edit codes must be EditKind values")
        edited = edit != EditKind.ORIGINAL
        if (source[edited] != -1).any() or (layer[edited] != PLAIN).any():
            raise ValueError("edited tokens must have source -1 and no layer")
        for name, a in (
            ("ptr", ptr),
            ("ids", ids),
            ("probs", probs),
            ("obs", obs),
            ("source", source),
            ("layer", layer),
            ("edit", edit),
        ):
            object.__setattr__(self, name, _readonly(a))
        object.__setattr__(self, "segments", segs)

    @property
    def n(self) -> int:
        """The number of tokens."""
        return int(self.obs.size)

    @property
    def tokens(self) -> np.ndarray:
        """The (n,) int64 observed token ids."""
        return self.ids[self.ptr[:-1] + self.obs]

    @property
    def p_hat(self) -> np.ndarray:
        """The (n,) float64 recorded probability of each observed token."""
        return self.probs[self.ptr[:-1] + self.obs]

    @property
    def labels(self) -> np.ndarray:
        """The (n,) per-token writer label; EDIT_LABEL for edit tokens."""
        names = np.array([s.label for s in self.segments] + [EDIT_LABEL])
        return names[self.source]

    def block(self, t: int) -> tuple[np.ndarray, np.ndarray]:
        """Return position t's candidate ids and probabilities."""
        if not 0 <= t < self.n:
            raise ValueError(f"position {t} outside [0, {self.n})")
        s = slice(int(self.ptr[t]), int(self.ptr[t + 1]))
        return self.ids[s], self.probs[s]


@dataclass
class _Builder:
    ids: list[np.ndarray]
    probs: list[np.ndarray]
    obs: list[int]
    source: list[int]
    layer: list[str]
    edit: list[int]

    @classmethod
    def empty(cls) -> _Builder:
        return cls([], [], [], [], [], [])

    def add(
        self,
        ids: np.ndarray,
        probs: np.ndarray,
        obs: int,
        source: int,
        layer: str = PLAIN,
        edit: EditKind = EditKind.ORIGINAL,
    ) -> None:
        self.ids.append(ids)
        self.probs.append(probs)
        self.obs.append(obs)
        self.source.append(source)
        self.layer.append(layer)
        self.edit.append(int(edit))

    def build(self, segments: Sequence[Segment]) -> ReplayText:
        sizes = [a.size for a in self.ids]
        cat = np.concatenate
        return ReplayText(
            ptr=cat([[0], np.cumsum(sizes, dtype=np.int64)]).astype(np.int64),
            ids=cat(self.ids) if sizes else np.zeros(0, dtype=np.int64),
            probs=cat(self.probs) if sizes else np.zeros(0),
            obs=np.array(self.obs, dtype=np.int64),
            source=np.array(self.source, dtype=np.int64),
            layer=np.array(self.layer, dtype="<U1"),
            edit=np.array(self.edit, dtype=np.int8),
            segments=tuple(segments),
        )


def _draw_nonces(
    rng: np.random.Generator, params: PPWParams
) -> tuple[int, int]:
    nu_p = int(rng.integers(0, 2**params.k_P))
    return nu_p, int(rng.integers(0, 2**params.k_O))


def replay_message(
    bank: ReplayBank,
    n: int,
    writer: Writer,
    params: PPWParams,
    rng: np.random.Generator,
    *,
    nu_P: int | None = None,
    nu_O: int | None = None,
) -> ReplayText:
    """Draw one replay message of n tokens (experiments notes §5.1.4).

    Draw order on `rng`: n bank rows (i.i.d., with replacement); for a
    watermarked writer the nonces left None (nu_P, then nu_O); a seed for
    the plain-draw generator; then per position the relabeled ids.

    Args:
        bank: Recorded bank (or class sub-bank).
        n: Tokens to draw (>= 1).
        writer: Text source; plain writers take no nonces.
        params: PPW parameters (message nonce scope).
        rng: Trial random generator.
        nu_P: Private nonce; drawn from `rng` when None.
        nu_O: Org nonce; drawn from `rng` when None.

    Returns:
        The message with one segment.
    """
    if not isinstance(n, int | np.integer) or n < 1:
        raise ValueError(f"n={n!r} must be an int >= 1")
    if params.nonce_scope != "message":
        raise ValueError("replay messages are message-scoped")
    rows = rng.integers(0, bank.n_rows, size=int(n))
    state = None
    if writer.watermarked:
        if nu_P is None:
            nu_P = int(rng.integers(0, 2**params.k_P))
        if nu_O is None:
            nu_O = int(rng.integers(0, 2**params.k_O))
    elif nu_P is not None or nu_O is not None:
        raise ValueError("plain writers take no nonces")
    rng_plain = np.random.default_rng(int(rng.integers(0, 2**63)))
    if writer.watermarked:
        state = start_message(
            writer.keys,
            params,
            writer.address,
            rng_plain,
            nu_P=nu_P,
            nu_O=nu_O,
            org_payload=writer.org_payload,
        )
    out = _Builder.empty()
    for row in rows:
        p = bank.row_probs(int(row))
        ids = relabel_ids(rng, p.size)
        if state is None:
            j = plain_index(p, rng_plain)
        else:
            token = sample_step(p, state, ids)
            j = int(np.flatnonzero(ids == token)[0])
        out.add(ids, p, j, 0)
    if state is not None:
        out.layer = list(state.layers)
    seg = Segment(
        label=writer.label,
        n=int(n),
        address=writer.address if writer.watermarked else None,
        nu_P=nu_P,
        nu_O=nu_O,
    )
    return out.build([seg])


def concat_texts(texts: Sequence[ReplayText]) -> ReplayText:
    """Concatenate replay texts as id sequences (segments in order).

    Args:
        texts: Texts to join (at least one).

    Returns:
        The joined text; segment indices are shifted accordingly.
    """
    if not texts:
        raise ValueError("need at least one text")
    offsets = np.cumsum([0] + [len(t.segments) for t in texts])
    ptrs, base = [np.zeros(1, dtype=np.int64)], 0
    for t in texts:
        ptrs.append(t.ptr[1:] + base)
        base += int(t.ptr[-1])
    return ReplayText(
        ptr=np.concatenate(ptrs),
        ids=np.concatenate([t.ids for t in texts]),
        probs=np.concatenate([t.probs for t in texts]),
        obs=np.concatenate([t.obs for t in texts]),
        source=np.concatenate(
            [
                np.where(t.source < 0, -1, t.source + o)
                for t, o in zip(texts, offsets, strict=False)
            ]
        ),
        layer=np.concatenate([t.layer for t in texts]),
        edit=np.concatenate([t.edit for t in texts]),
        segments=tuple(s for t in texts for s in t.segments),
    )


def splice(
    bank: ReplayBank,
    parts: Sequence[tuple[Writer, int]],
    params: PPWParams,
    rng: np.random.Generator,
) -> ReplayText:
    """Concatenate independently generated segments (§5.1.7, E10).

    Each part is its own replay message (own first-h skip and evidence
    scope). Equal writers share nonces, drawn from `rng` once each in order
    of first appearance before any segment, so owner 75 + human 60 + owner
    75 is one owner codeword interrupted by human text [novel].

    Args:
        bank: Recorded bank.
        parts: (writer, tokens) per segment, in text order.
        params: PPW parameters.
        rng: Trial random generator.

    Returns:
        The spliced text; `source` gives each token's segment.
    """
    if not parts:
        raise ValueError("need at least one part")
    nonces: dict[Writer, tuple[int, int]] = {}
    for writer, _ in parts:
        if writer.watermarked and writer not in nonces:
            nonces[writer] = _draw_nonces(rng, params)
    texts = []
    for writer, n in parts:
        nu_p, nu_o = nonces.get(writer, (None, None))
        texts.append(
            replay_message(bank, n, writer, params, rng, nu_P=nu_p, nu_O=nu_o)
        )
    return concat_texts(texts)


def _resample_excluding(p: np.ndarray, j: int, rng: np.random.Generator) -> int:
    """Return an index != j drawn from p restricted to the other entries.

    Falls back to the last entry (the tail pseudo-token) when the others
    have no mass (§5.1.6: p_t(x_t) = 1).
    """
    rest = p.copy()
    rest[j] = 0.0
    total = float(rest.sum())
    if total > 0.0:
        return int(rng.choice(rest.size, p=rest / total))
    if j == p.size - 1:
        raise ValueError("the tail pseudo-token holds all the mass")
    return p.size - 1


def edit_tokens(
    text: ReplayText,
    q: float,
    bank: ReplayBank,
    rng: np.random.Generator,
) -> ReplayText:
    """Apply mixed token edits (experiments notes §5.1.6) [novel].

    `edit_count(q, n)` positions are drawn uniformly without replacement
    (n = pre-edit length); each is independently a substitute (y ~ p_t
    given y != x_t; p_hat stays p_t), an insert after it (a uniform bank
    row with fresh ids, y ~ that row; p_hat = that row) or a delete. Draw
    order on `rng`: positions, kinds, then per edited position in text
    order.

    Args:
        text: Text to edit.
        q: Edit rate in [0, 1].
        bank: Bank for inserted tokens.
        rng: Random generator.

    Returns:
        The edited text (substituted and inserted tokens have source -1).
    """
    m = edit_count(q, text.n)
    pos = np.sort(rng.choice(text.n, size=m, replace=False)) if m else []
    kinds = rng.integers(0, 3, size=m)
    ops = dict(zip([int(t) for t in pos], kinds.tolist(), strict=True))
    out = _Builder.empty()
    for t in range(text.n):
        kind = ops.get(t)
        if kind == _DEL:
            continue
        ids, p = text.block(t)
        if kind == _SUB:
            j = _resample_excluding(p, int(text.obs[t]), rng)
            out.add(ids, p, j, -1, edit=EditKind.SUBSTITUTED)
        else:
            out.add(
                ids,
                p,
                int(text.obs[t]),
                int(text.source[t]),
                str(text.layer[t]),
                EditKind(int(text.edit[t])),
            )
        if kind == _INS:
            p_new = bank.row_probs(int(rng.integers(0, bank.n_rows)))
            ids_new = relabel_ids(rng, p_new.size)
            out.add(
                ids_new,
                p_new,
                plain_index(p_new, rng),
                -1,
                edit=EditKind.INSERTED,
            )
    return out.build(text.segments)


@dataclass(frozen=True, eq=False)
class VerifierInputs:
    """What a model-aware verifier reads for each token position.

    Attributes:
        tokens: (n,) int64 observed token ids.
        p_hat: (n,) float64 scoring probability of each observed token.
        top_ids: (n, k) int64 top-k candidate ids by p_hat, ascending id
            within a row (ties at the k-th value to the lowest id), -1
            padded.
        top_p: (n, k) float64 their p_hat, 0 padded.
        top_count: (n,) int64 valid entries per row.
    """

    tokens: np.ndarray
    p_hat: np.ndarray
    top_ids: np.ndarray
    top_p: np.ndarray
    top_count: np.ndarray

    def __post_init__(self) -> None:
        n = np.shape(self.tokens)[0] if np.ndim(self.tokens) == 1 else -1
        k = np.shape(self.top_ids)[-1] if np.ndim(self.top_ids) == 2 else -1
        shapes = (np.shape(self.p_hat), np.shape(self.top_count))
        if n < 0 or k < 1 or shapes != ((n,), (n,)):
            raise ValueError("tokens, p_hat, top_count must be (n,)")
        if np.shape(self.top_ids) != (n, k) or np.shape(self.top_p) != (n, k):
            raise ValueError("top_ids and top_p must be (n, k)")
        if n and not 0 <= np.min(self.top_count) <= np.max(self.top_count) <= k:
            raise ValueError(f"top_count must lie in [0, {k}]")

    def top(self, t: int) -> tuple[np.ndarray, np.ndarray]:
        """Return position t's top-k candidate ids and probabilities."""
        c = int(self.top_count[t])
        return self.top_ids[t, :c], self.top_p[t, :c]


def verifier_inputs(text: ReplayText, k: int = MATCH_TOP) -> VerifierInputs:
    """Return the verifier view of a replay text (p_hat := recorded p).

    Feed `top(t)` with `tokens[t]` and `p_hat[t]` to
    `stats.match_candidates`, and `p_hat` to `stats.lr_coefficients`.

    Args:
        text: Replay text (after any edits).
        k: Candidates per position (the draft's top-64).

    Returns:
        Arrays aligned with `text.tokens`.
    """
    if k < 1:
        raise ValueError(f"k={k} must be >= 1")
    n = text.n
    top_ids = np.full((n, k), -1, dtype=np.int64)
    top_p = np.zeros((n, k), dtype=np.float64)
    top_count = np.zeros(n, dtype=np.int64)
    for t in range(n):
        ids, p = text.block(t)
        order = np.argsort(ids, kind="stable")
        idx, tp = top_candidates(p[order], k)
        c = idx.size
        top_ids[t, :c] = ids[order][idx]
        top_p[t, :c] = tp
        top_count[t] = c
    arrays = (text.tokens, text.p_hat, top_ids, top_p, top_count)
    return VerifierInputs(*(_readonly(np.asarray(a)) for a in arrays))
