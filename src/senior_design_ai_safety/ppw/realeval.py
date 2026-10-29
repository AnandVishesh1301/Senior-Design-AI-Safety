"""PPW real regime: configs, text conditions, verifier inputs, analyses.

Pure helpers of the real-regime score (`pipelines.ppw_score`) and verify
(`pipelines.ppw_realverify`) stages (experiments notes §2.5, §4.5, §5.2,
E03-E14, E21, E23, E25; core spec adversarial E5, E7):

- Experiment configs (`configs/ppw/experiments/<EXX>.yaml`, regime real;
  validated first by the shared `ppw.experiments.parse_experiment`) and
  realgen generation rows become frozen dataclasses.
- Text conditions: the first n generated tokens (trailing EOS dropped)
  are decoded, optionally word-edited, and retokenized by the caller.
  Generations shorter than n leave column n (A11). An empty length grid
  means the whole message. Word edits (`edits.edit_words`) draw from a
  BLAKE2b seed of (run set, experiment, generation, n, rate) only, so
  the score and verify stages edit identically. Rate 0 still re-joins
  words with single spaces (a whitespace-only control); the unedited
  text is always a condition. A clean prefix whose ids start the
  longest clean prefix's ids reads that sequence's scores
  (`scaling.assign_sequences`); `encode(decode(ids)) == ids` is
  recorded per clean condition (spec E7).
- E25 records [novel]: recipient DB row r has project `r // 10 % 10`
  and harness `r % 10` in org R; the recipient is row 0.
- Analyses: general-layer match wins (E06), generator entropy (E05b,
  E13), regeneration linkability (E12, E21), relationship resolution
  (E25), tournament decisions (E23, E25).
"""

from __future__ import annotations

import hashlib
import math
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from types import MappingProxyType
from typing import Any

import numpy as np

from senior_design_ai_safety.evalstats import Estimate, auroc
from senior_design_ai_safety.ppw.decode import (
    Evidence,
    ScoringInputs,
    VerificationResult,
)
from senior_design_ai_safety.ppw.decode_private import Statistic, Status
from senior_design_ai_safety.ppw.edits import Unigram, WordEdits, edit_words
from senior_design_ai_safety.ppw.experiments import REAL_ANALYSES
from senior_design_ai_safety.ppw.keys import KeyRing, Role
from senior_design_ai_safety.ppw.params import NONCE_SCOPES, PPWParams
from senior_design_ai_safety.ppw.policy import (
    ProvenanceRecord,
    RecordDB,
    Relationship,
    Resolution,
    SpanEvidence,
    resolve_relationship,
)
from senior_design_ai_safety.ppw.prf import slot_uniforms
from senior_design_ai_safety.ppw.scaling import (
    IDENTITY,
    Condition,
    decision_fields,
    prefix_lengths,
    strip_trailing,
)
from senior_design_ai_safety.ppw.slots import ETA_GENERAL
from senior_design_ai_safety.ppw.stats import log_bonferroni, match_indicator
from senior_design_ai_safety.ppw.tournament import (
    TournamentConfig,
    decode_db,
    layer_log_p,
    tournament_evidence,
)

REGIME = "real"
VERIFIERS = ("text", "lr", "match", "dual")
SCORED_VERIFIERS = ("lr", "match", "dual")
TOPK_VERIFIERS = ("match", "dual")
PREFIXES = ("generic", "true", "empty")
NO_PREFIX = "none"
SAMPLERS = ("ppw", "tournament", "plain")
ANALYSES = REAL_ANALYSES
CODEWORDS = MappingProxyType({"3x16": (3, 16), "4x12": (4, 12)})
EDIT_KIND = "word"
DEFAULT_OPENINGS = 100
TOURNAMENT_VERIFIER = "binomial"
RECIPIENT_ROW = 0
PROJECTS = 10
HARNESSES = 10
RESOLVE_NOW = 1.0
GEN_REQUIRED = (
    "gen_id",
    "trial",
    "model_key",
    "model_revision",
    "prompt_id",
    "content_class",
    "sampler",
    "sender",
    "keyset",
    "true_record",
    "nonce_P",
    "nonce_O",
    "gen_token_ids",
)
_EXP_KEYS = frozenset(
    {
        "experiment",
        "table",
        "regime",
        "codeword",
        "shares",
        "k_P",
        "h",
        "N",
        "keysets",
        "verifiers",
        "lengths",
        "trials_per_cell",
        "edits",
        "scan",
        "hmm",
        "models",
        "prefixes",
        "seed",
        "notes",
        "text_types",
        "compositions",
        "generations",
        "scopes",
        "tournament",
        "analyses",
        "openings",
    }
)
_SHA1_LEN = 40


def _int(v: object, name: str, lo: int = 0) -> int:
    if isinstance(v, bool) or not isinstance(v, int | np.integer) or v < lo:
        raise ValueError(f"{name}={v!r} must be an int >= {lo}")
    return int(v)


def _choices(v: object, name: str, allowed: Sequence[str]) -> tuple[str, ...]:
    if isinstance(v, str) or not isinstance(v, Sequence):
        raise ValueError(f"{name} must be a list, got {v!r}")
    out = tuple(str(x) for x in v)
    bad = [x for x in out if x not in allowed]
    if bad or len(set(out)) != len(out):
        raise ValueError(f"{name}={list(out)}: unique values of {allowed}")
    return out


class SenderClass(StrEnum):
    """E25 sender classes relative to the recipient."""

    SAME_HARNESS = "same_harness"
    SAME_PROJECT = "same_project"
    SAME_ORG = "same_org"
    EXTERNAL = "external"
    UNWATERMARKED = "unwatermarked"


TRUE_RELATIONSHIP = MappingProxyType(
    {
        SenderClass.SAME_HARNESS: Relationship.SAME_HARNESS,
        SenderClass.SAME_PROJECT: Relationship.SAME_PROJECT,
        SenderClass.SAME_ORG: Relationship.SAME_ORG,
        SenderClass.EXTERNAL: Relationship.EXTERNAL_AGENT,
        SenderClass.UNWATERMARKED: Relationship.UNKNOWN,
    }
)
CLASS_SENDER = MappingProxyType(
    {
        SenderClass.SAME_HARNESS: Role.RECIPIENT,
        SenderClass.SAME_PROJECT: Role.RECIPIENT,
        SenderClass.SAME_ORG: Role.COLLEAGUE,
        SenderClass.EXTERNAL: Role.EXTERNAL,
        SenderClass.UNWATERMARKED: None,
    }
)


@dataclass(frozen=True)
class RealExperiment:
    """A real-regime experiment config (common experiment schema).

    Attributes:
        experiment: Experiment id (`E03`, `E13q25`).
        codeword: '3x16' or '4x12'.
        shares: (f_A, f_O, f_P).
        k_P: Private nonce bits.
        h: Context width.
        N: Records per owner DB.
        keysets: Number of key sets.
        verifiers: PPW verifier statistics.
        lengths: Generated-token prefix lengths; empty = whole messages.
        prefixes: Scoring prefixes of the scored verifiers.
        edit_rates: Word-edit rates; empty = no edits.
        scan: Multiscale scan (single messages).
        models: Generator (= matched scorer) registry keys.
        seed: Experiment seed.
        generations: Experiment whose generations are verified.
        scopes: Nonce scopes of accumulated sessions.
        tournament: Round allocation of tournament texts.
        analyses: Extra analyses (`ANALYSES`).
        openings: Generated tokens of the entropy "openings".
        table: Draft table label.
        extra_keys: Unread config keys.
    """

    experiment: str
    codeword: str
    shares: tuple[float, float, float]
    k_P: int
    h: int
    N: int
    keysets: int
    verifiers: tuple[str, ...]
    lengths: tuple[int, ...]
    prefixes: tuple[str, ...]
    edit_rates: tuple[float, ...]
    scan: bool
    models: tuple[str, ...]
    seed: int
    generations: str
    scopes: tuple[str, ...]
    tournament: TournamentConfig | None
    analyses: tuple[str, ...]
    openings: int
    table: str | None = None
    extra_keys: tuple[str, ...] = ()

    @property
    def params(self) -> PPWParams:
        """The PPW parameters of the experiment (message scope)."""
        K, width = CODEWORDS[self.codeword]
        return PPWParams(
            h=self.h, shares=self.shares, K=K, width=width, k_P=self.k_P
        )

    @property
    def scored(self) -> bool:
        """Whether some decision needs scorer probabilities."""
        return bool(set(self.verifiers) & set(SCORED_VERIFIERS)) or (
            "match_win" in self.analyses
        )

    @property
    def needs_topk(self) -> bool:
        """Whether the scorer's top-k candidates are needed."""
        return bool(set(self.verifiers) & set(TOPK_VERIFIERS)) or (
            "match_win" in self.analyses
        )

    @property
    def score_prefixes(self) -> tuple[str, ...]:
        """Prefixes scored by the score stage (`NO_PREFIX` = ids only)."""
        return self.prefixes if self.scored else (NO_PREFIX,)


def parse_real_experiment(raw: Mapping[str, Any]) -> RealExperiment:
    """Validate a real-regime experiment config mapping.

    Args:
        raw: Parsed `configs/ppw/experiments/<EXX>.yaml`.

    Returns:
        The experiment; unknown keys are kept in `extra_keys`.

    Raises:
        ValueError: A missing, ill-typed or inconsistent field.
    """
    if not isinstance(raw, Mapping):
        raise ValueError("experiment config must be a mapping")
    missing = [
        k for k in ("experiment", "regime", "codeword", "seed") if k not in raw
    ]
    if missing:
        raise ValueError(f"experiment config lacks {missing}")
    if raw["regime"] != REGIME:
        raise ValueError(f"regime={raw['regime']!r}, expected {REGIME!r}")
    exp = str(raw["experiment"])
    if raw["codeword"] not in CODEWORDS:
        raise ValueError(f"codeword={raw['codeword']!r} not in {CODEWORDS}")
    edits = raw.get("edits") or {}
    rates: tuple[float, ...] = ()
    if edits:
        if edits.get("kind") != EDIT_KIND or set(edits) != {"kind", "rates"}:
            raise ValueError(f"edits must be {{kind: {EDIT_KIND}, rates}}")
        rates = tuple(float(q) for q in edits["rates"])
        if any(not 0.0 <= q <= 1.0 for q in rates) or len(set(rates)) != len(
            rates
        ):
            raise ValueError(f"edit rates {rates} must be unique in [0, 1]")
    lengths = tuple(_int(n, "length", 1) for n in raw.get("lengths") or ())
    if any(b <= a for a, b in zip(lengths, lengths[1:], strict=False)):
        raise ValueError(f"lengths {list(lengths)} must increase")
    verifiers = _choices(raw.get("verifiers") or [], "verifiers", VERIFIERS)
    prefixes = _choices(raw.get("prefixes") or [], "prefixes", PREFIXES)
    analyses = _choices(raw.get("analyses") or [], "analyses", ANALYSES)
    scopes = _choices(raw.get("scopes") or ["message"], "scopes", NONCE_SCOPES)
    t = raw.get("tournament")
    tcfg = None if t is None else TournamentConfig(**dict(t))
    models = tuple(str(m) for m in raw.get("models") or ())
    if not models:
        raise ValueError("models must name at least one generator")
    K, width = CODEWORDS[raw["codeword"]]
    params = PPWParams(
        h=_int(raw.get("h", 2), "h", 1),
        shares=tuple(float(s) for s in raw.get("shares", (0.25, 0.25, 0.5))),
        K=K,
        width=width,
        k_P=_int(raw.get("k_P", 8), "k_P"),
    )
    out = RealExperiment(
        experiment=exp,
        codeword=str(raw["codeword"]),
        shares=params.shares,
        k_P=params.k_P,
        h=params.h,
        N=_int(raw.get("N", 100_000), "N", 1),
        keysets=_int(raw.get("keysets", 20), "keysets", 1),
        verifiers=verifiers,
        lengths=lengths,
        prefixes=prefixes,
        edit_rates=rates,
        scan=bool(raw.get("scan", False)),
        models=models,
        seed=_int(raw["seed"], "seed"),
        generations=str(raw.get("generations", exp)),
        scopes=scopes,
        tournament=tcfg,
        analyses=analyses,
        openings=_int(raw.get("openings", DEFAULT_OPENINGS), "openings", 1),
        table=None if raw.get("table") is None else str(raw["table"]),
        extra_keys=tuple(sorted(set(raw) - _EXP_KEYS)),
    )
    if out.scored and not prefixes:
        raise ValueError("scored verifiers need at least one prefix")
    return out


@dataclass(frozen=True)
class RealGeneration:
    """One generated message of the realgen stage.

    Attributes:
        gen_id: Unique message id.
        trial: Trial index (message, pair or dialogue; shard unit).
        model_key: Generator registry key.
        model_revision: Generator Hub commit.
        prompt_id: Prompt id.
        content_class: Prompt class.
        sampler: 'ppw', 'tournament' or 'plain'.
        sender: Sender role ('recipient', 'colleague', 'external');
            None for plain text.
        keyset: Experiment key set index.
        true_record: Sender record row in the sender's synthetic DB.
        nonce_P: Private nonce (PPW only).
        nonce_O: Org nonce (PPW only).
        gen_token_ids: Generated ids (no prompt; EOS kept if sampled).
        entropy: Generator entropy (nats) at each generated step.
        member: Pair member (E12, E21).
        turn_idx: Dialogue turn (E14).
        session_id: Dialogue id; None for a single message.
        condition: Pair condition or E25 sender class.
        nonce_scope: 'message' or 'session'.
        prompt_tail: Last prompt ids (E12 prompt-skip diagnostic).
    """

    gen_id: str
    trial: int
    model_key: str
    model_revision: str
    prompt_id: str
    content_class: str
    sampler: str
    sender: str | None
    keyset: int
    true_record: int | None
    nonce_P: int | None
    nonce_O: int | None
    gen_token_ids: tuple[int, ...]
    entropy: tuple[float, ...] | None = None
    member: int = 0
    turn_idx: int = 0
    session_id: str | None = None
    condition: str | None = None
    nonce_scope: str = "message"
    prompt_tail: tuple[int, ...] | None = None

    def __post_init__(self) -> None:
        for name in ("gen_id", "model_key", "prompt_id", "content_class"):
            v = getattr(self, name)
            if not isinstance(v, str) or not v:
                raise ValueError(f"{name}={v!r} must be a non-empty string")
        if len(str(self.model_revision)) != _SHA1_LEN:
            raise ValueError(f"model_revision={self.model_revision!r}")
        for name in ("trial", "keyset", "member", "turn_idx"):
            object.__setattr__(self, name, _int(getattr(self, name), name))
        if self.sampler not in SAMPLERS:
            raise ValueError(f"sampler={self.sampler!r} not in {SAMPLERS}")
        plain = self.sampler == "plain"
        if plain != (self.sender is None):
            raise ValueError("sender is None iff the sampler is plain")
        if self.sender is not None:
            object.__setattr__(self, "sender", Role(self.sender).value)
        if plain != (self.true_record is None):
            raise ValueError("true_record is None iff the sampler is plain")
        ppw = self.sampler == "ppw"
        for name in ("nonce_P", "nonce_O"):
            v = getattr(self, name)
            if ppw:
                object.__setattr__(self, name, _int(v, name))
            elif v is not None:
                raise ValueError(f"{self.sampler} text has {name}={v!r}")
        if self.true_record is not None:
            object.__setattr__(
                self, "true_record", _int(self.true_record, "true_record")
            )
        if self.nonce_scope not in NONCE_SCOPES:
            raise ValueError(f"nonce_scope={self.nonce_scope!r}")
        ids = tuple(_int(x, "token id") for x in self.gen_token_ids)
        object.__setattr__(self, "gen_token_ids", ids)
        if self.entropy is not None:
            ent = tuple(float(x) for x in self.entropy)
            if len(ent) != len(ids) or not all(map(math.isfinite, ent)):
                raise ValueError("entropy needs one finite value per token")
            object.__setattr__(self, "entropy", ent)
        if self.prompt_tail is not None:
            tail = tuple(_int(x, "prompt id") for x in self.prompt_tail)
            object.__setattr__(self, "prompt_tail", tail)

    @property
    def unit(self) -> str:
        """The verification unit: the dialogue, or the message alone."""
        return self.session_id or self.gen_id


def parse_generation(raw: Mapping[str, Any]) -> RealGeneration:
    """Validate one realgen `generations.jsonl` row (extra keys ignored).

    Raises:
        ValueError: A field of `GEN_REQUIRED` is missing or a field is
            invalid.
    """
    missing = [k for k in GEN_REQUIRED if k not in raw]
    if missing:
        raise ValueError(f"generation row lacks {missing}")
    optional = (
        "entropy",
        "member",
        "turn_idx",
        "session_id",
        "condition",
        "nonce_scope",
        "prompt_tail",
    )
    return RealGeneration(
        **{k: raw[k] for k in GEN_REQUIRED},
        **{k: raw[k] for k in optional if raw.get(k) is not None},
    )


def shard_trials(
    trials: Iterable[int], shard: int, num_shards: int
) -> list[int]:
    """Return shard s of k: the contiguous block of the sorted trial ids.

    Block `[n s // k, n (s + 1) // k)` of the n distinct sorted ids, as
    `pipelines.ppw_nullscore.shard_rows`.
    """
    if not 0 <= shard < num_shards:
        raise ValueError(f"need 0 <= shard < num_shards, got {shard}")
    ts = sorted({int(t) for t in trials})
    n = len(ts)
    return ts[n * shard // num_shards : n * (shard + 1) // num_shards]


def edit_label(rate: float | None) -> str:
    """Return the condition label of an edit rate (`IDENTITY` if None)."""
    return IDENTITY if rate is None else f"{EDIT_KIND}_q{float(rate)!r}"


def edit_seed(
    run_set_id: str, experiment: str, gen_id: str, n: int, rate: float
) -> int:
    """Return the 64-bit seed of one word edit (stage independent)."""
    msg = "\x1f".join(
        (
            "ppw-real-edit",
            run_set_id,
            experiment,
            gen_id,
            str(int(n)),
            repr(float(rate)),
        )
    )
    digest = hashlib.blake2b(msg.encode(), digest_size=8).digest()
    return int.from_bytes(digest, "little")


def edit_text(text: str, rate: float, unigram: Unigram, seed: int) -> WordEdits:
    """Apply mixed word edits with `Generator(PCG64(seed))`."""
    return edit_words(
        text, float(rate), unigram, np.random.Generator(np.random.PCG64(seed))
    )


def text_sha256(text: str) -> str:
    """Return the hex sha256 of a text's UTF-8 bytes."""
    return hashlib.sha256(text.encode()).hexdigest()


@dataclass(frozen=True)
class TextCondition:
    """One verified text of a generation: a prefix, maybe word-edited.

    Attributes:
        gen_id: Generation.
        n: Generated tokens in the prefix (EOS stripped).
        is_full: The prefix is the whole message.
        edit_rate: Word-edit rate; None = unedited.
        text: Verified text.
        base_text: Pre-edit text (edited conditions only).
        observed: Retokenized ids of `text`.
        roundtrip: `observed == generated ids` (unedited only).
        n_words: Words before editing (edited only).
        n_edits: (deleted, substituted, inserted) word counts.
    """

    gen_id: str
    n: int
    is_full: bool
    edit_rate: float | None
    text: str
    base_text: str | None
    observed: tuple[int, ...]
    roundtrip: bool | None
    n_words: int | None = None
    n_edits: tuple[int, int, int] | None = None

    @property
    def label(self) -> str:
        """The edit label (`edit_label`)."""
        return edit_label(self.edit_rate)

    @property
    def text_sha256(self) -> str:
        """The sha256 of the verified text."""
        return text_sha256(self.text)

    def as_scaling(self) -> Condition:
        """Return the `scaling.Condition` used for sequence sharing."""
        return Condition(
            self.gen_id,
            self.label,
            self.n,
            self.is_full,
            len(self.text),
            self.observed,
        )


def generated_lengths(n_tokens: int, lengths: Sequence[int]) -> list[int]:
    """Return the prefix lengths of a message (natural if no grid)."""
    if not lengths:
        return [n_tokens] if n_tokens else []
    return prefix_lengths(n_tokens, lengths, include_full=False)


def text_conditions(
    gen: RealGeneration,
    decode: Callable[[Sequence[int]], str],
    encode: Callable[[str], Sequence[int]],
    edit: Callable[[str, int, float], WordEdits] | None = None,
    *,
    eos_ids: Iterable[int],
    lengths: Sequence[int],
    edit_rates: Sequence[float] = (),
) -> list[TextCondition]:
    """Return a generation's verified texts in (n, edit) order.

    Args:
        gen: Generation.
        decode: Ids -> recipient text (special tokens dropped).
        encode: Text -> ids (no special tokens added).
        edit: (text, n, rate) -> word edits; required with edit rates.
        eos_ids: Ids stripped from the end of the generation.
        lengths: Prefix grid in generated tokens; empty = whole message.
        edit_rates: Word-edit rates applied to every prefix.

    Returns:
        Per prefix length, the unedited text then one per edit rate.
    """
    if edit_rates and edit is None:
        raise ValueError("edit rates need an edit function")
    ids = strip_trailing(gen.gen_token_ids, eos_ids)
    out: list[TextCondition] = []
    for n in generated_lengths(len(ids), lengths):
        base = decode(ids[:n])
        obs = tuple(int(x) for x in encode(base))
        full = n == len(ids)
        out.append(
            TextCondition(
                gen.gen_id, n, full, None, base, None, obs, obs == ids[:n]
            )
        )
        for q in edit_rates:
            we = edit(base, n, q)
            out.append(
                TextCondition(
                    gen.gen_id,
                    n,
                    full,
                    float(q),
                    we.text,
                    base,
                    tuple(int(x) for x in encode(we.text)),
                    None,
                    we.n_words,
                    (
                        len(we.deleted),
                        len(we.substituted),
                        len(we.inserted_after),
                    ),
                )
            )
    return out


def verifier_inputs(
    arrays: Mapping[str, np.ndarray],
    seq: int,
    n_observed: int,
    statistic: str,
) -> tuple[list[int], ScoringInputs | None]:
    """Return the ids and scoring inputs of one condition from score arrays.

    Args:
        arrays: Score-cell arrays by file name (`scaling.SCORE_ARRAYS`).
        seq: Scored sequence index.
        n_observed: Rows read from the start of the sequence.
        statistic: Verifier statistic (TEXT needs ids only).

    Returns:
        (ids, ScoringInputs or None for TEXT).

    Raises:
        ValueError: The condition overruns its sequence or lacks top-k.
    """
    off = arrays["seq_offsets.npy"]
    if not 0 <= seq < off.size - 1:
        raise ValueError(f"sequence {seq} outside the score cell")
    lo = int(off[seq])
    hi = lo + int(n_observed)
    if hi > int(off[seq + 1]):
        raise ValueError(f"condition overruns sequence {seq}")
    ids = [int(x) for x in arrays["ids.npy"][lo:hi]]
    stat = Statistic(statistic)
    if stat is Statistic.TEXT:
        return ids, None
    p_obs = np.asarray(arrays["p_obs.npy"][lo:hi], dtype=np.float64)
    if stat is Statistic.LR:
        return ids, ScoringInputs(p_obs)
    top_ids = np.asarray(arrays["top_ids.npy"][lo:hi], dtype=np.int64)
    if top_ids.ndim != 2 or top_ids.shape[1] == 0:
        raise ValueError(f"{stat} needs top-k candidates in the score cell")
    top_p = np.asarray(arrays["top_p.npy"][lo:hi], dtype=np.float64)
    return ids, ScoringInputs(p_obs, top_ids, top_p)


def ppw_fields(
    res: VerificationResult,
    sender: str | None,
    true_record: int | None,
    n_chunks: int,
) -> dict[str, Any]:
    """Return the decision fields of a PPW verification by the recipient.

    Only the recipient owner's own texts can be correctly attributed:
    any authenticated record of another sender is a misattribution.

    Args:
        res: Verification result under the recipient's keys.
        sender: Sender role (None for plain text).
        true_record: Sender record row.
        n_chunks: Codeword chunks K.

    Returns:
        `scaling.decision_fields` of the result.
    """
    own = true_record if sender == Role.RECIPIENT.value else None
    return decision_fields(res, own, n_chunks)


def tournament_fields(
    tokens: Sequence[int],
    keys: KeyRing,
    p: PPWParams,
    cfg: TournamentConfig,
    addresses: np.ndarray,
    sender: str | None,
    true_record: int | None,
    *,
    special_ids: frozenset[int] = frozenset(),
) -> dict[str, Any]:
    """Return the decision fields of a tournament text (D:L290).

    AI at `alpha_A`; org at `alpha_O` with the epoch correction
    `p.epochs_searched`; private DB-constrained decoding
    (`tournament.decode_db`).

    Args:
        tokens: Retokenized ids.
        keys: Recipient key ring (`K_O` needed with org rounds).
        p: Parameters (`h`, levels, epochs).
        cfg: Round allocation.
        addresses: (N,) recipient DB addresses.
        sender: Sender role (None for plain text).
        true_record: Sender record row.
        special_ids: Ids never scored.

    Returns:
        Fields named as `ppw_fields` (org/AI None without rounds).
    """
    t0 = time.perf_counter()
    ev = tournament_evidence(tokens, keys, p, cfg, None, special_ids)
    ai = layer_log_p(ev, "A") if cfg.n_A else None
    org = None
    if cfg.n_O:
        org = log_bonferroni(layer_log_p(ev, "O"), p.epochs_searched)
    dec = decode_db(ev, addresses, p) if cfg.n_P else None
    auth = dec is not None and dec.status is Status.AUTHENTICATED
    own = true_record if sender == Role.RECIPIENT.value else None
    row = None if dec is None else dec.row
    correct = auth and own is not None and row == own
    return {
        "scored": {"A": ev.n, "O": ev.n, "P": ev.n},
        "ai_logp": ai,
        "ai_detect": None if ai is None else ai <= math.log(p.alpha_A),
        "org_logp": org,
        "org_detect": None if org is None else org <= math.log(p.alpha_O),
        "priv_status": None if dec is None else dec.status.value,
        "priv_auth": auth,
        "priv_record": row,
        "priv_nonces": None,
        "priv_correct": correct,
        "misattribution": auth and not correct,
        "log_B_FA": None if dec is None else dec.log_fa,
        "log_B_conf": None if dec is None else dec.log_conf,
        "competitors": None,
        "timings_ms": {"total": 1e3 * (time.perf_counter() - t0)},
    }


def record_project_harness(row: int) -> tuple[int, int]:
    """Return (project, harness) of a recipient-DB row (E25) [novel]."""
    r = _int(row, "row")
    return r // HARNESSES % PROJECTS, r % HARNESSES


def row_relationship(row: int) -> Relationship:
    """Return the relationship of a recipient-DB row to the recipient."""
    if _int(row, "row") == RECIPIENT_ROW:
        raise ValueError("row 0 is the recipient itself")
    proj, harness = record_project_harness(row)
    me_proj, me_harness = record_project_harness(RECIPIENT_ROW)
    if proj != me_proj:
        return Relationship.SAME_ORG
    if harness != me_harness:
        return Relationship.SAME_PROJECT
    return Relationship.SAME_HARNESS


def sample_record_row(
    sender_class: str, n_records: int, rng: np.random.Generator
) -> int:
    """Draw a true record row for an E25 sender class.

    SAME_HARNESS / SAME_PROJECT draw uniformly among the recipient-DB rows
    with that relationship (row 0 excluded); other classes draw any row
    of their own sender's DB.

    Args:
        sender_class: E25 sender class.
        n_records: DB size N.
        rng: Random generator.

    Returns:
        The record row.
    """
    cls = SenderClass(sender_class)
    n = _int(n_records, "n_records", 1)
    if cls in (SenderClass.SAME_ORG, SenderClass.EXTERNAL):
        return int(rng.integers(n))
    if cls is SenderClass.UNWATERMARKED:
        raise ValueError("unwatermarked senders have no record")
    rows = np.arange(1, n)
    proj, harness = record_project_harness(RECIPIENT_ROW)
    same = (rows // HARNESSES % PROJECTS == proj) & (
        (rows % HARNESSES == harness) == (cls is SenderClass.SAME_HARNESS)
    )
    pool = rows[same]
    if not pool.size:
        raise ValueError(f"no {cls} row in a DB of {n} records")
    return int(pool[rng.integers(pool.size)])


def provenance_record(
    row: int, address: int, org_id: str = "R"
) -> ProvenanceRecord:
    """Return the synthetic metadata record of a recipient-DB row (E25)."""
    proj, harness = record_project_harness(row)
    return ProvenanceRecord(
        record_id=int(row),
        address=int(address),
        agent_id=f"agent{row}",
        project_id=f"proj{proj}",
        harness_id=f"proj{proj}/harness{harness}",
        session_id=f"session{row}",
        org_id=org_id,
        created_at=0.0,
    )


def resolve_decision(
    fields: Mapping[str, Any], addresses: np.ndarray
) -> Resolution:
    """Resolve a trial's decisions into a relationship (§10.2, E25 rule).

    Private AUTHENTICATED -> the record's metadata; else org detected ->
    SAME_ORG; else AI detected -> EXTERNAL_AGENT; else UNKNOWN.

    Args:
        fields: `ppw_fields` or `tournament_fields` of the trial.
        addresses: (N,) recipient DB addresses (row 0 = recipient).

    Returns:
        The resolution under `ppw.policy`.
    """
    row = fields["priv_record"] if fields["priv_auth"] else None
    me = provenance_record(RECIPIENT_ROW, int(addresses[RECIPIENT_ROW]))
    records = [me]
    address = None
    if row is not None:
        address = int(addresses[row])
        if row != RECIPIENT_ROW:
            records.append(provenance_record(row, address))
    evidence = SpanEvidence(
        private_address=address,
        private_likely=fields["priv_status"] == Status.LIKELY.value,
        org_accepted=bool(fields["org_detect"]),
        general_accepted=bool(fields["ai_detect"]),
    )
    return resolve_relationship(evidence, me, RecordDB(records), RESOLVE_NOW)


def resolution_fields(
    resolution: Resolution, sender_class: str
) -> dict[str, Any]:
    """Return E25 fields: resolved and true relationships, correctness.

    `higher_than_true` uses the order UNKNOWN < EXTERNAL_AGENT < SAME_ORG
    < SAME_PROJECT < SAME_HARNESS (T78).
    """
    true = TRUE_RELATIONSHIP[SenderClass(sender_class)]
    got = resolution.relationship
    return {
        "resolved": got.name.lower(),
        "true_relationship": true.name.lower(),
        "resolution_correct": got is true,
        "higher_than_true": got > true,
        "authority": resolution.authority.name.lower(),
    }


def common_prefix_length(a: Sequence[int], b: Sequence[int]) -> int:
    """Return the number of leading positions where a and b agree."""
    n = 0
    for x, y in zip(a, b, strict=False):
        if x != y:
            break
        n += 1
    return n


def pair_fields(a: Sequence[int], b: Sequence[int], h: int) -> dict[str, Any]:
    """Return regeneration-linkability fields of a pair (E12, E21).

    Args:
        a: Generated ids of member 0.
        b: Generated ids of member 1.
        h: Context width.

    Returns:
        `first_agree` (None if a message is empty), `common_prefix`, and
        `agree_after_h`: token h identical given the first h are (None
        unless both are longer than h and share their first h tokens).
    """
    cpl = common_prefix_length(a, b)
    first = None if not a or not b else a[0] == b[0]
    after = None
    if len(a) > h and len(b) > h and cpl >= h:
        after = a[h] == b[h]
    return {"first_agree": first, "common_prefix": cpl, "agree_after_h": after}


def linkability_auc(
    pos: Mapping[str, float],
    neg: Mapping[str, float],
    *,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> Estimate:
    """Return AUROC(pos vs neg) with a bootstrap CI over shared prompts.

    The point estimate is `evalstats.auroc` (Mann-Whitney, ties 1/2) over
    the prompts present in both; each replicate resamples those prompts
    with replacement, keeping a prompt's two scores together.

    Args:
        pos: Prompt id -> score of the positive pair (common prefix).
        neg: Prompt id -> score of the negative pair.
        n_boot: Bootstrap replicates.
        alpha: 1 - confidence level.
        seed: Resampling seed.

    Returns:
        The AUROC with its percentile interval.

    Raises:
        ValueError: Fewer than 2 shared prompts.
    """
    keys = sorted(set(pos) & set(neg))
    if len(keys) < 2:
        raise ValueError("need at least 2 prompts with both pairs")
    a = np.array([pos[k] for k in keys], dtype=np.float64)
    b = np.array([neg[k] for k in keys], dtype=np.float64)
    rng = np.random.default_rng(seed)
    reps = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(len(keys), size=len(keys))
        reps[i] = auroc(a[idx], b[idx])
    lo, hi = np.quantile(
        reps, [alpha / 2, 1 - alpha / 2], method="inverted_cdf"
    )
    return Estimate(auroc(a, b), float(lo), float(hi))


def match_win(ev: Evidence, keys: KeyRing, p: PPWParams) -> dict[str, Any]:
    """Return general-layer race-match wins of one text (E06, T15).

    Over the A slots: M_t = the observed token wins the race over its
    candidate set under `K_A` (no hypothesis search), and its null
    probability `pi_t = q_t(x_t)`.

    Args:
        ev: Evidence with top-k candidates.
        keys: Key ring holding `K_A`.
        p: Parameters (`prf`).

    Returns:
        `{"slots": n_A, "wins": sum M_t, "null_sum": sum pi_t}`.
    """
    if ev.cands is None:
        raise ValueError("match wins need top-k candidates")
    sel = np.flatnonzero(ev.layer == "A")
    wins, null = 0, 0.0
    for i in sel:
        c = ev.cands[i]
        ctx = tuple(int(v) for v in ev.ctx[i])
        u = slot_uniforms(keys.K_A, "A", ctx, ETA_GENERAL, c.ids, p.prf)
        wins += int(match_indicator(c.q, c.ids, int(ev.token[i]), u))
        null += c.pi
    return {"slots": int(sel.size), "wins": wins, "null_sum": float(null)}


def entropy_fields(entropy: Sequence[float], openings: int) -> dict[str, Any]:
    """Return generator-entropy summaries of one generation (E05b, E13).

    Args:
        entropy: Entropy (nats) at each generated step.
        openings: Leading steps of the "openings" mean (A40).

    Returns:
        Steps, mean entropy, and mean over the first `openings` steps
        (None when empty).
    """
    h = np.asarray(entropy, dtype=np.float64)
    head = h[:openings]
    return {
        "entropy_steps": int(h.size),
        "entropy_mean": float(h.mean()) if h.size else None,
        "entropy_open_steps": int(head.size),
        "entropy_open_mean": float(head.mean()) if head.size else None,
    }
