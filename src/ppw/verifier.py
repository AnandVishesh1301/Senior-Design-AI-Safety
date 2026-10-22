"""Verifier: finds which agent run, if any, wrote each part of a text (D1 3).

Text-only verification: for a fixed hypothesis the score
Y = sum_t -log(1 - u_t(x_t)) is Gamma(n, 1) under the null. When a scoring
model supplies the probability p_t of each observed token, the model-aware
test uses the lower tail of Z = sum_t min(a_t E_t, B) with a_t = 1/p_t - 1 and
E_t = -log u_t(x_t), bounded with Chernoff (paper section 3.3). The private search
covers every (run, nonce) pair in the Registry, pays for that search in its
false-match bound, and bounds confusion with the owner's other runs by the
chunks they share with the winner. Matches are scanned over multiscale
windows and localized with a two-state HMM over private-slot evidence.
"""

from collections.abc import Callable, Sequence
import dataclasses
import itertools
import math

import numpy as np
from scipy import special

from ppw import keys as keys_lib
from ppw import prf
from ppw import registry as registry_lib

FALSE_MATCH_LIMIT = 1e-9
CONFUSION_LIMIT = 1e-6
GENERAL_LIMIT = 1e-3
ORG_LIMIT = 1e-6
MIN_WINDOW = 32
WINDOW_GROWTH = 1.5
HMM_SWITCH = 0.02
HMM_POSTERIOR = 0.9
BOUNDARY_TRIM = 12
# Starting mean of -log(1 - u) for the race winner, about H_{1/p}. The HMM
# refits it per text with a few EM steps, since it depends on entropy.
WATERMARK_MEAN = 2.0
MU_RANGE = (1.2, 10.0)
EM_STEPS = 5
# Trusted runs must start and end at a slot with at least this much evidence
# (log likelihood ratio, nats) under the model-aware test.
EDGE_EVIDENCE = 1.0
# Localizer for the model-aware test. "hmm": posterior-marked slots trimmed
# to evidence. "cut": trust every slot of an accepted match, then remove
# contiguous stretches whose summed log likelihood ratio is at most
# -CUT_EVIDENCE (evidence they were not written by the matched run).
# "whole": an accepted match owns the whole text. It keeps every teammate
# token but gives up splice detection, so it relies on the replay guard
# (policy.ContextGate) to stop a verified post being reused with text added.
LOCALIZER = "hmm"
CUT_EVIDENCE = 4.6
_NONCES = 2**prf.NONCE_BITS
CLIP_B = 8.0
_LAMBDAS = np.concatenate([[0.0], np.logspace(-4, 3, 120)])
_CHUNK_VALUES = np.arange(2**prf.CHUNK_BITS, dtype=np.uint64)


@dataclasses.dataclass(frozen=True)
class Span:
    """Verification result for one span of tokens (D0 I9, D1 output).

    Attributes:
        start: First token position.
        end: One past the last token position.
        general_signal: The general layer test passed on this span.
        organization_signal: The org layer test passed on this span.
        hidden_run_id: The matched run, or None.
        nonce: The matched message nonce, or None.
        run_record: The Registry record for the run, or None.
        false_match_bound: Chance the match is a foreign false match.
        confusion_bound: Chance it is another of the owner's runs.
        accepted: Whether both bounds passed.
    """

    start: int
    end: int
    general_signal: bool
    organization_signal: bool
    hidden_run_id: int | None = None
    nonce: int | None = None
    run_record: registry_lib.RunRecord | None = None
    false_match_bound: float | None = None
    confusion_bound: float | None = None
    accepted: bool = False


@dataclasses.dataclass(frozen=True)
class _Scored:
    position: int
    layer: prf.Layer
    context: tuple[int, ...]


@dataclasses.dataclass(frozen=True)
class _Match:
    run_id: int
    nonce: int
    chunks: tuple[int, ...]
    false_match: float
    confusion: float


def gamma_sf(y: float, n: int) -> float:
    """Upper tail of Gamma(n, 1) at y; 1 when there is no evidence."""
    if n <= 0:
        return 1.0
    return float(special.gammaincc(n, y))


def lr_tail(z: float, a: np.ndarray) -> float:
    """Chernoff bound on Pr0(sum_t min(a_t E_t, B) <= z), E_t ~ Exp(1)."""
    a = np.asarray(a, dtype=np.float64)
    a = a[a > 1e-12]
    if len(a) == 0:
        return 1.0
    lam = _LAMBDAS[:, None]
    r = np.exp(-(lam + 1.0 / a[None, :]) * CLIP_B)
    m = (1.0 - r) / (1.0 + lam * a[None, :]) + r
    log_bound = lam[:, 0] * z + np.log(m).sum(axis=1)
    return float(min(1.0, np.exp(log_bound.min())))


def scored_positions(
    tokens: Sequence[int],
    general_key: bytes,
    shares: tuple[float, float, float] = prf.LAYER_SHARES,
) -> list[_Scored]:
    """Positions that carry signal: first occurrence of each context."""
    seen = set()
    out = []
    for t in range(prf.CONTEXT_WIDTH, len(tokens)):
        context = tuple(int(x) for x in tokens[t - prf.CONTEXT_WIDTH:t])
        if context in seen:
            continue
        seen.add(context)
        out.append(_Scored(t, prf.assign_layer(general_key, context, shares),
                            context))
    return out


class Verifier:
    """Reads provenance out of token sequences for one owner.

    Args:
        keyring: The owner's keys.
        registry: The owner's Provenance Registry, or None if unavailable.
        search_size: Number of runs to pay for in the false-match bound. At
            least the Registry size; set it higher to be conservative.
        windows: Whether to scan multiscale windows for short owner spans.
        shares: Layer shares (general, org, private); must match the sampler.
    """

    def __init__(
        self,
        keyring: keys_lib.KeyRing,
        registry: registry_lib.Registry | None,
        search_size: int | None = None,
        windows: bool = True,
        shares: tuple[float, float, float] = prf.LAYER_SHARES,
        localizer: str | None = None,
        single: tuple[int, int] | None = None,
    ) -> None:
        # One-bit mode: a whole team shares one (run, nonce) codeword, and
        # the verifier asks only "is this the team's", paying for one
        # hypothesis instead of every run and nonce.
        self._single = single
        # None follows the module-level LOCALIZER at each call.
        self.localizer = localizer
        self._shares = shares
        self._keys = keyring
        self._registry = registry
        self._search_size = search_size
        self._windows = windows
        self._masks = keyring.mask_table().astype(np.int64)
        # Diagnostics from the most recent verify call.
        self.last_diag: dict = {}

    def _layer_scores(
        self, tokens: Sequence[int], scored: list[_Scored], layer: prf.Layer
    ) -> dict[int, float]:
        key = (
            self._keys.general_key
            if layer == prf.Layer.GENERAL
            else self._keys.org_key
        )
        out = {}
        for s in scored:
            if s.layer != layer:
                continue
            seed = prf.context_seed(key, layer, s.context)
            u = prf.uniforms(seed, 0, tokens[s.position])
            out[s.position] = float(-np.log1p(-u))
        return out

    def _private_scores(
        self,
        tokens: Sequence[int],
        scored: list[_Scored],
        probs: Sequence[float] | None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None,
               np.ndarray | None]:
        """Per private slot and chunk value: text-only and model-aware stats.

        Returns:
            positions, chunk_idx, scores (-log(1 - u), text-only, higher means
            more watermark-like), lr (-min(a E, B) or None), and a (or None).
        """
        priv = [s for s in scored if s.layer == prf.Layer.PRIVATE]
        positions = np.array([s.position for s in priv], dtype=np.int64)
        chunk_idx = np.array(
            [prf.assign_chunk(self._keys.private_key, s.context) for s in priv],
            dtype=np.int64,
        )
        shape = (len(priv), len(_CHUNK_VALUES))
        scores = np.empty(shape, dtype=np.float32)
        lr = a = None
        if probs is not None:
            p = np.clip(np.asarray(probs, dtype=np.float64)[positions],
                        1e-12, 1.0)
            a = 1.0 / p - 1.0
            lr = np.empty(shape, dtype=np.float32)
        for i, s in enumerate(priv):
            seed = prf.context_seed(self._keys.private_key, s.layer, s.context)
            u = prf.uniforms(seed, _CHUNK_VALUES, tokens[s.position])
            scores[i] = -np.log1p(-u)
            if lr is not None:
                lr[i] = -np.minimum(a[i] * -np.log(u), CLIP_B)
        return positions, chunk_idx, scores, lr, a

    def _search(
        self,
        chunk_idx: np.ndarray,
        scores: np.ndarray,
        rows: np.ndarray,
        tail: Callable[[float, np.ndarray], float],
        candidates: np.ndarray | None = None,
    ) -> _Match | None:
        """Best (run, nonce) over the given private slots, with its bounds.

        Args:
            chunk_idx: Chunk carried by each private slot.
            scores: Per-slot statistic for every chunk value; higher is more
                watermark-like.
            rows: Which slots to use.
            tail: Null tail probability of a summed score over given slots.
            candidates: If given, only these run IDs are searched and the
                false-match bound pays for them alone. The confusion bound
                still counts competitors across the whole Registry.
        """
        if self._registry is None or len(rows) == 0:
            return None
        run_ids, base = self._registry.chunk_table()
        if len(run_ids) == 0:
            return None
        base = base.astype(np.int64)
        tables = np.zeros((prf.NUM_CHUNKS, len(_CHUNK_VALUES)))
        for j in range(prf.NUM_CHUNKS):
            sel = rows[chunk_idx[rows] == j]
            if len(sel):
                tables[j] = scores[sel].sum(axis=0, dtype=np.float64)
        if self._single is not None:
            run, nonce = self._single
            where = np.flatnonzero(run_ids == run)
            if len(where) == 0:
                return None
            chunks = tuple(int(base[where[0], j] ^ self._masks[nonce, j])
                           for j in range(prf.NUM_CHUNKS))
            y = float(sum(tables[j][chunks[j]]
                          for j in range(prf.NUM_CHUNKS)))
            return _Match(run_id=run, nonce=nonce, chunks=chunks,
                          false_match=min(1.0, tail(y, rows)),
                          confusion=0.0)
        # Hypothesis values: (N, 256) per chunk.
        vals = [base[:, j, None] ^ self._masks[None, :, j]
                for j in range(prf.NUM_CHUNKS)]
        total = sum(tables[j][vals[j]] for j in range(prf.NUM_CHUNKS))
        searched = len(run_ids)
        if candidates is not None:
            keep = np.isin(run_ids, candidates)
            searched = int(keep.sum())
            if searched == 0:
                return None
            total = np.where(keep[:, None], total, -np.inf)
        best = np.unravel_index(int(np.argmax(total)), total.shape)
        y = float(total[best])
        chunks = tuple(int(vals[j][best]) for j in range(prf.NUM_CHUNKS))
        if candidates is None:
            hypotheses = max(searched, self._search_size or 0) * _NONCES
        else:
            hypotheses = searched * _NONCES
        false_match = min(1.0, hypotheses * tail(y, rows))
        # Confusion: competitors matching the winner except on subset D.
        eq = [vals[j] == chunks[j] for j in range(prf.NUM_CHUNKS)]
        confusion = 0.0
        for size in range(1, prf.NUM_CHUNKS + 1):
            for d in itertools.combinations(range(prf.NUM_CHUNKS), size):
                pattern = np.ones_like(eq[0])
                for j in range(prf.NUM_CHUNKS):
                    pattern &= ~eq[j] if j in d else eq[j]
                count = int(pattern.sum())
                if count == 0:
                    continue
                y_d = float(sum(tables[j][chunks[j]] for j in d))
                rows_d = rows[np.isin(chunk_idx[rows], d)]
                confusion += count * tail(y_d, rows_d)
        return _Match(
            run_id=int(run_ids[best[0]]),
            nonce=int(best[1]),
            chunks=chunks,
            false_match=false_match,
            confusion=min(1.0, confusion),
        )

    def _scan(
        self,
        chunk_idx: np.ndarray,
        scores: np.ndarray,
        rows: np.ndarray,
        tail: Callable[[float, np.ndarray], float],
        candidates: np.ndarray | None = None,
    ) -> _Match | None:
        """Whole-text search plus multiscale windows, Bonferroni-corrected."""
        whole = self._search(chunk_idx, scores, rows, tail, candidates)
        if whole is None or not self._windows:
            return whole
        if (2 * whole.false_match <= FALSE_MATCH_LIMIT / 4
                and 2 * whole.confusion <= CONFUSION_LIMIT):
            # p_scan <= 2 p_whole, so the whole-text match already passes
            # with the scan's correction; windows cannot change acceptance.
            return dataclasses.replace(
                whole,
                false_match=2 * whole.false_match,
                confusion=2 * whole.confusion,
            )
        windows = []
        length = MIN_WINDOW
        while length < len(rows):
            stride = max(1, int(length) // 4)
            for start in range(0, len(rows) - int(length) + 1, stride):
                windows.append(rows[start:start + int(length)])
            length *= WINDOW_GROWTH
        best = dataclasses.replace(
            whole,
            false_match=min(1.0, 2 * whole.false_match),
            confusion=min(1.0, 2 * whole.confusion),
        )
        n_win = len(windows)
        for w in windows:
            m = self._search(chunk_idx, scores, w, tail, candidates)
            if m is None:
                continue
            fm = min(1.0, 2 * n_win * m.false_match)
            if fm < best.false_match:
                best = dataclasses.replace(
                    m,
                    false_match=fm,
                    confusion=min(1.0, 2 * n_win * m.confusion),
                )
        return best

    def _localize(
        self,
        positions: np.ndarray,
        chunk_idx: np.ndarray,
        scores: np.ndarray,
        rows: np.ndarray,
        chunks: tuple[int, ...],
        lr: np.ndarray | None = None,
        p_priv: np.ndarray | None = None,
    ) -> np.ndarray:
        """Posterior-marked private slots (bool per row) for one match.

        With scoring-model probabilities, the emission is the paper's
        per-slot log likelihood ratio -log p - min(a E, B) at the matched
        chunk. Without them it falls back to an Exp(1) vs Exp(mu) model of
        the text-only score, with mu refit by EM.
        """
        localizer = self.localizer or LOCALIZER
        if localizer == "whole":
            return np.ones(len(rows), dtype=bool)
        cols = np.array(chunks)[chunk_idx[rows]]
        if lr is not None:
            log_lr = -np.log(p_priv[rows]) + lr[rows, cols].astype(np.float64)
            if localizer == "cut":
                return _cut_null_stretches(log_lr, CUT_EVIDENCE)
            marked = _forward_backward(log_lr) >= HMM_POSTERIOR
            return _trim_to_evidence(marked, log_lr, EDGE_EVIDENCE)
        e = scores[rows, cols].astype(np.float64)
        mu = WATERMARK_MEAN
        for _ in range(EM_STEPS):
            post = _forward_backward(_exp_log_lr(e, mu))
            mu = float(np.clip((post * e).sum() / max(post.sum(), 1e-9),
                               MU_RANGE[0], MU_RANGE[1]))
        return _forward_backward(_exp_log_lr(e, mu)) >= HMM_POSTERIOR

    def verify(
        self,
        tokens: Sequence[int],
        probs: Sequence[float] | None = None,
        candidates: Sequence[int] | None = None,
    ) -> list[Span]:
        """Labels each span of a token sequence with its provenance.

        Args:
            tokens: Token ids of the text, as read.
            probs: Scoring-model probability of each token given the ones
                before it, or None for the text-only test.
            candidates: Run IDs to test first, normally the reader's current
                harness. Each match is then accepted if either the candidate
                search or the full search passes at half the false-match
                limit, so the union keeps the overall limit.

        Returns:
            Spans covering [0, len(tokens)) in order.
        """
        tokens = [int(t) for t in tokens]
        n_tok = len(tokens)
        if n_tok == 0:
            return []
        scored = scored_positions(tokens, self._keys.general_key,
                                  self._shares)
        general = self._layer_scores(tokens, scored, prf.Layer.GENERAL)
        org = self._layer_scores(tokens, scored, prf.Layer.ORG)
        positions, chunk_idx, scores, lr, a = self._private_scores(
            tokens, scored, probs)
        def text_tail(y: float, rows: np.ndarray) -> float:
            return gamma_sf(y, len(rows))

        def lr_tail_rows(y: float, rows: np.ndarray) -> float:
            return lr_tail(-y, a[rows])

        # With a scorer, test both statistics (the dual test): a mismatched
        # scorer can hide evidence the text-only test still sees.
        tests = [(scores, text_tail)]
        if lr is not None:
            tests = [(lr, lr_tail_rows)] + tests
        owner = np.full(n_tok, -1, dtype=np.int64)
        matches: list[_Match] = []
        remaining = np.arange(len(positions))
        self.last_diag = {
            "n_tokens": n_tok,
            "scored_slots": len(scored),
            "private_slots": int(len(positions)),
            "best_false_match": None,
            "best_confusion": None,
            "matches": 0,
        }
        if self._single is not None:
            candidates = None
        cand = None if candidates is None else np.asarray(candidates)
        stages = [cand, None] if cand is not None else [None]
        # Every (statistic, search) pair gets an equal share of the limit,
        # so by the union bound the overall false-match limit holds.
        limit = FALSE_MATCH_LIMIT / (len(tests) * len(stages))
        while len(remaining) >= 8:
            m = None
            via_lr = False
            for stat, tail in tests:
                for stage in stages:
                    trial = self._scan(chunk_idx, stat, remaining, tail, stage)
                    if trial is None:
                        continue
                    if (m is None or trial.false_match < m.false_match):
                        m = trial
                    if (trial.false_match <= limit
                            and trial.confusion <= CONFUSION_LIMIT):
                        m = trial
                        via_lr = stat is lr
                        break
                if (m is not None and m.false_match <= limit
                        and m.confusion <= CONFUSION_LIMIT):
                    break
            if m is not None and self.last_diag["best_false_match"] is None:
                self.last_diag["best_false_match"] = m.false_match
                self.last_diag["best_confusion"] = m.confusion
            if (
                m is None
                or m.false_match > limit
                or m.confusion > CONFUSION_LIMIT
            ):
                break
            # Localize with the statistic that accepted the match.
            marked = self._localize(
                positions, chunk_idx, scores, remaining, m.chunks,
                lr if via_lr else None,
                1.0 / (a + 1.0) if via_lr else None,
            )
            if not marked.any():
                break
            idx = len(matches)
            matches.append(m)
            self.last_diag["matches"] = len(matches)
            _paint(owner, positions[remaining], marked, idx)
            remaining = remaining[~marked]
        return self._spans(owner, matches, general, org)

    def _spans(
        self,
        owner: np.ndarray,
        matches: list[_Match],
        general: dict[int, float],
        org: dict[int, float],
    ) -> list[Span]:
        spans = []
        start = 0
        for t in range(1, len(owner) + 1):
            if t < len(owner) and owner[t] == owner[start]:
                continue
            spans.append(self._span(start, t, owner[start], matches,
                                    general, org))
            start = t
        return spans

    def _span(
        self,
        start: int,
        end: int,
        idx: int,
        matches: list[_Match],
        general: dict[int, float],
        org: dict[int, float],
    ) -> Span:
        def layer_pass(scores: dict[int, float], limit: float) -> bool:
            vals = [v for p, v in scores.items() if start <= p < end]
            return gamma_sf(sum(vals), len(vals)) <= limit

        span = Span(
            start=start,
            end=end,
            general_signal=layer_pass(general, GENERAL_LIMIT),
            organization_signal=layer_pass(org, ORG_LIMIT),
        )
        if idx < 0:
            return span
        m = matches[idx]
        record = None
        if self._registry is not None:
            try:
                record = self._registry.lookup(m.run_id)
            except registry_lib.RegistryError:
                record = None
        return dataclasses.replace(
            span,
            hidden_run_id=m.run_id,
            nonce=m.nonce,
            run_record=record,
            false_match_bound=m.false_match,
            confusion_bound=m.confusion,
            accepted=record is not None,
        )


def _cut_null_stretches(log_lr: np.ndarray, threshold: float) -> np.ndarray:
    """Marks every slot, then unmarks stretches with evidence against.

    Repeatedly finds the contiguous run of still-marked slots with the
    smallest summed log likelihood ratio (Kadane on the negated values) and
    unmarks it while that sum is at most -threshold.
    """
    marked = np.ones(len(log_lr), dtype=bool)
    while True:
        best, best_lo, best_hi = 0.0, -1, -1
        run, lo = 0.0, 0
        for i in range(len(log_lr)):
            if not marked[i]:
                run, lo = 0.0, i + 1
                continue
            if run > 0:
                run, lo = 0.0, i
            run += log_lr[i]
            if run < best:
                best, best_lo, best_hi = run, lo, i + 1
        if best > -threshold or best_lo < 0:
            return marked
        marked[best_lo:best_hi] = False


def _trim_to_evidence(
    marked: np.ndarray, log_lr: np.ndarray, floor: float
) -> np.ndarray:
    """Shrinks each marked run until both ends are slots with real evidence.

    Near-deterministic tokens carry no evidence either way, so the HMM lets
    a low-entropy foreign stretch next to owner text keep the owner's state.
    Trust is only granted up to the outermost slots whose log likelihood
    ratio is at least floor.
    """
    out = marked.copy()
    n = len(marked)
    i = 0
    while i < n:
        if not marked[i]:
            i += 1
            continue
        j = i
        while j < n and marked[j]:
            j += 1
        strong = np.flatnonzero(log_lr[i:j] >= floor)
        out[i:j] = False
        if len(strong):
            out[i + strong[0]:i + strong[-1] + 1] = True
        i = j
    return out


def _exp_log_lr(e: np.ndarray, mu: float) -> np.ndarray:
    """Text-only emission: log density ratio of Exp(mean mu) to Exp(1)."""
    return -math.log(mu) - e / mu + e


def _forward_backward(log_lr: np.ndarray) -> np.ndarray:
    """Posterior of the watermarked state per slot, two-state HMM.

    Args:
        log_lr: Per-slot log likelihood ratio, watermarked vs not.
    """
    stay = math.log(1 - HMM_SWITCH)
    move = math.log(HMM_SWITCH)
    trans = np.array([[stay, move], [move, stay]])
    emit = np.stack([np.zeros_like(log_lr), log_lr], axis=1)
    n = len(log_lr)
    fwd = np.zeros((n, 2))
    bwd = np.zeros((n, 2))
    fwd[0] = math.log(0.5) + emit[0]
    for i in range(1, n):
        fwd[i] = special.logsumexp(fwd[i - 1][:, None] + trans, axis=0)
        fwd[i] += emit[i]
    for i in range(n - 2, -1, -1):
        bwd[i] = special.logsumexp(trans + emit[i + 1] + bwd[i + 1], axis=1)
    post = fwd + bwd
    post -= special.logsumexp(post, axis=1, keepdims=True)
    return np.exp(post[:, 1])


def _paint(
    owner: np.ndarray, slot_pos: np.ndarray, marked: np.ndarray, idx: int
) -> None:
    """Marks tokens owned by match idx, trimming internal boundaries.

    A token between two private slots takes the state of the slot before it;
    tokens before the first slot take the first slot's state. Owned runs are
    then trimmed by BOUNDARY_TRIM tokens wherever they meet unowned text.
    """
    n_tok = len(owner)
    state = np.zeros(n_tok, dtype=bool)
    for i, pos in enumerate(slot_pos):
        end = slot_pos[i + 1] if i + 1 < len(slot_pos) else n_tok
        begin = 0 if i == 0 else pos
        state[begin:end] = marked[i]
    trimmed = state.copy()
    for t in range(1, n_tok):
        if state[t] != state[t - 1]:
            lo, hi = max(0, t - BOUNDARY_TRIM), min(n_tok, t + BOUNDARY_TRIM)
            trimmed[lo:hi] = False
    owner[trimmed & (owner < 0)] = idx

