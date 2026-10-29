"""PPW scaling study: verification-time axes, nested DBs, transforms, laws.

Scaling notes `20261006_scaling_latency.md` (SCL): every text is generated
once; length (prefixes), record-DB size N, MAS transforms, verifier
statistic and scorer vary at verification time, one axis at a time
against the spec arm (§4). Pure parts of the score and verify stages and
of the analysis:

- Conditions: one observed sequence of a trial, a generated-token prefix
  or a transformed full message, retokenized by the caller. A prefix
  reuses the scores of the full sequence when its ids are a prefix of it
  (causal scorer) [novel].
- Nested DBs `DB_N = {pi(i) : i < N}`; true records lie below `min N`,
  so every true record is in every DB and the N axis is paired (§4.5)
  [novel].
- MAS transforms (§4.7) through `ppw.edits`. The OpenAI tool-call path is
  vLLM's hermes parser: `json.dumps(call["arguments"], ensure_ascii=False)`
  per `<tool_call>` block (`vllm/tool_parsers/hermes_tool_parser.py:37-39,
  89-104`), equal to `json.dumps(json.loads(args), ensure_ascii=False)`.
  JSON round-trips first strip one surrounding code fence [novel].
- Tokens-to-accept per trial (MarkMyWords size via `evalstats`), the
  evidence law d(p) = H - 1 + sum p^2 and the predictor
  `n* = c_v L_req / (f_P kappa d_P)` (§3.1, §3.3) [novel predictor].
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from numbers import Real
from typing import Any

import numpy as np

from senior_design_ai_safety.evalstats import (
    cp_upper_bound,
    summarize_tokens_to_detect,
    tokens_to_detect,
    wilson_ci,
)
from senior_design_ai_safety.ppw.codeword import (
    build_index,
    feistel_tables,
    synthetic_addresses,
)
from senior_design_ai_safety.ppw.decode import VerificationResult
from senior_design_ai_safety.ppw.decode_private import (
    DecodeIndex,
    Status,
    decode_index,
    index_from_chunks,
)
from senior_design_ai_safety.ppw.edits import (
    collapse_whitespace,
    embed_quote,
    json_roundtrip,
    strip_emphasis,
)
from senior_design_ai_safety.ppw.keys import KeyRing
from senior_design_ai_safety.ppw.params import (
    NONCE_SCOPES,
    PPWParams,
    share_fractions,
)
from senior_design_ai_safety.ppw.stats import scan_windows

IDENTITY = "none"
TRANSFORMS = (
    IDENTITY,
    "json_default",
    "json_compact",
    "json_indent2",
    "hermes_args",
    "ws_collapse",
    "md_strip",
    "quote_start",
    "quote_end",
)
GEN_FIELDS = (
    "trial_id",
    "model_key",
    "model_revision",
    "temperature",
    "content_class",
    "prompt_id",
    "keyset",
    "watermarked",
    "true_record",
    "nonce_P",
    "nonce_O",
    "nonce_scope",
    "session_id",
    "turn_idx",
    "gen_token_ids",
)
SCORE_CONDITIONS = "conditions.jsonl"
TOKEN_STATS = "token_stats.jsonl"
SCORE_ARRAYS = (
    "ids.npy",
    "p_obs.npy",
    "top_ids.npy",
    "top_p.npy",
    "seq_offsets.npy",
)
WATERMARK_DECISIONS = {
    "ai": "ai_detect",
    "org": "org_detect",
    "private": "priv_correct",
}
NULL_DECISIONS = {
    "ai": "ai_detect",
    "org": "org_detect",
    "private": "priv_auth",
}
_JSON_STYLES = {
    "json_default": "default",
    "json_compact": "compact",
    "json_indent2": "indent2",
}
_TOOL_CALL = re.compile(
    r"<tool_call>(.*?)</tool_call>|<tool_call>(.*)", re.DOTALL
)
_FENCE = re.compile(r"\A\s*```[^\n]*\n(.*?)\n?```\s*\Z", re.DOTALL)
_SIZE = re.compile(r"-(\d+(?:\.\d+)?)[bB](?=-|$)")
_SHA1 = re.compile(r"[0-9a-f]{40}")
_LN10 = math.log(10.0)


def _int(v: object, name: str, lo: int = 0) -> int:
    if not isinstance(v, int | np.integer) or isinstance(v, bool) or v < lo:
        raise ValueError(f"{name}={v!r} must be an int >= {lo}")
    return int(v)


def _text(v: object, name: str) -> str:
    if not isinstance(v, str) or not v:
        raise ValueError(f"{name}={v!r} must be a non-empty string")
    return v


@dataclass(frozen=True)
class GenRecord:
    """One generated message (a `ppw_scale_gen` row).

    Attributes:
        trial_id: Message id, unique in the study.
        model_key: Generator key in the model registry.
        model_revision: Generator Hub commit.
        temperature: Generation temperature.
        content_class: Content class.
        prompt_id: Prompt id (bootstrap cluster).
        keyset: Experiment key set index.
        watermarked: Sampled with PPW; False for unwatermarked controls.
        true_record: Sender record row in the owner DB (None for controls).
        nonce_P: Private nonce (None for controls).
        nonce_O: Org nonce (None for controls).
        nonce_scope: 'message' or 'session'.
        session_id: Session id; None for a single message.
        turn_idx: Message index in its session.
        gen_token_ids: Generated ids, without the prompt.
    """

    trial_id: str
    model_key: str
    model_revision: str
    temperature: float
    content_class: str
    prompt_id: str
    keyset: int
    watermarked: bool
    true_record: int | None
    nonce_P: int | None
    nonce_O: int | None
    nonce_scope: str
    session_id: str | None
    turn_idx: int
    gen_token_ids: tuple[int, ...]

    def __post_init__(self) -> None:
        for name in ("trial_id", "model_key", "content_class", "prompt_id"):
            _text(getattr(self, name), name)
        if not _SHA1.fullmatch(str(self.model_revision)):
            raise ValueError(f"model_revision={self.model_revision!r}")
        t = self.temperature
        if not isinstance(t, Real) or isinstance(t, bool) or not t > 0:
            raise ValueError(f"temperature={t!r} must be > 0")
        if not math.isfinite(t):
            raise ValueError("temperature must be finite")
        _int(self.keyset, "keyset")
        _int(self.turn_idx, "turn_idx")
        if not isinstance(self.watermarked, bool):
            raise ValueError("watermarked must be a bool")
        for name in ("true_record", "nonce_P", "nonce_O"):
            v = getattr(self, name)
            if self.watermarked:
                _int(v, name)
            elif v is not None:
                raise ValueError(f"control row has {name}={v!r}")
        if self.nonce_scope not in NONCE_SCOPES:
            raise ValueError(f"nonce_scope={self.nonce_scope!r}")
        if self.session_id is not None:
            _text(self.session_id, "session_id")
        ids = tuple(_int(x, "token id") for x in self.gen_token_ids)
        object.__setattr__(self, "gen_token_ids", ids)
        object.__setattr__(self, "temperature", float(t))

    @property
    def group(self) -> str:
        """The sharding unit: the session, or the message alone."""
        return self.session_id or self.trial_id


def parse_gen_row(raw: Mapping[str, Any]) -> GenRecord:
    """Validate one `generations.jsonl` row of the generation stage.

    Raises:
        ValueError: A field of `GEN_FIELDS` is missing or invalid.
    """
    missing = [k for k in GEN_FIELDS if k not in raw]
    if missing:
        raise ValueError(f"generation row lacks {missing}")
    return GenRecord(**{k: raw[k] for k in GEN_FIELDS})


def strip_trailing(ids: Sequence[int], drop: Iterable[int]) -> tuple[int, ...]:
    """Return `ids` without its trailing run of `drop` ids (EOS)."""
    drop = frozenset(drop)
    end = len(ids)
    while end and ids[end - 1] in drop:
        end -= 1
    return tuple(ids[:end])


def check_grid(grid: Sequence[int], name: str = "grid") -> tuple[int, ...]:
    """Return a non-empty, strictly increasing grid of ints >= 1.

    Raises:
        ValueError: Otherwise.
    """
    g = tuple(_int(v, name, 1) for v in grid)
    if not g or any(b <= a for a, b in zip(g, g[1:], strict=False)):
        raise ValueError(f"{name}={list(grid)} must be strictly increasing")
    return g


def prefix_lengths(
    n_tokens: int, grid: Sequence[int], include_full: bool
) -> list[int]:
    """Return the prefix lengths verified for a message (SCL §4.3).

    A message enters the cells L of the grid with L <= its natural length;
    with `include_full`, its natural length is added.

    Args:
        n_tokens: Generated tokens of the message (EOS excluded).
        grid: Prefix lengths in generated tokens.
        include_full: Also verify the whole message.

    Returns:
        Increasing lengths.
    """
    n = _int(n_tokens, "n_tokens")
    out = [L for L in check_grid(grid) if L <= n]
    if include_full and n >= 1 and n not in out:
        out.append(n)
    return out


def model_family_size(hub_id: str) -> tuple[str, float]:
    """Return (family, billions of parameters) from a Hub id's name.

    `Qwen/Qwen2.5-7B-Instruct` -> ('Qwen2.5', 7.0).

    Raises:
        ValueError: The name has no `-<size>B` component.
    """
    name = hub_id.rsplit("/", 1)[-1]
    m = _SIZE.search(name)
    if m is None:
        raise ValueError(f"no size in {hub_id!r}")
    return name[: m.start()], float(m.group(1))


def _unfence(text: str) -> str:
    m = _FENCE.match(text)
    return m.group(1) if m else text


def hermes_arguments(text: str) -> str:
    """Return the tool-call arguments a hermes-parsing server delivers.

    One `json.dumps(arguments, ensure_ascii=False)` per `<tool_call>`
    block, joined with newlines [novel join].

    Raises:
        ValueError: No block, or a block that is not a JSON call object
            with `arguments`.
    """
    blocks = _TOOL_CALL.findall(text)
    if not blocks:
        raise ValueError("no <tool_call> block")
    out = []
    for closed, open_ in blocks:
        call = json.loads(closed or open_)
        if not isinstance(call, dict) or "arguments" not in call:
            raise ValueError("tool call without arguments")
        out.append(json.dumps(call["arguments"], ensure_ascii=False))
    return "\n".join(out)


def apply_transform(
    name: str, text: str, other_text: str | None = None
) -> str | None:
    """Return the text a recipient sees after a MAS transform (SCL §4.7).

    Args:
        name: One of `TRANSFORMS`.
        text: The decoded owner message.
        other_text: Another agent's message (quote transforms).

    Returns:
        The transformed text, or None if the transform does not apply
        (not JSON, no tool call, no partner message).
    """
    if name == IDENTITY:
        return text
    if name in _JSON_STYLES:
        try:
            return json_roundtrip(_unfence(text), _JSON_STYLES[name]).text
        except json.JSONDecodeError:
            return None
    if name == "hermes_args":
        try:
            return hermes_arguments(text)
        except ValueError:
            return None
    if name == "ws_collapse":
        return collapse_whitespace(text).text
    if name == "md_strip":
        return strip_emphasis(text).text
    if name in ("quote_start", "quote_end"):
        if other_text is None:
            return None
        return embed_quote(text, other_text, name.removeprefix("quote_")).text
    raise ValueError(f"unknown transform {name!r}")


def _hash_int(key: str) -> int:
    return int.from_bytes(
        hashlib.blake2b(key.encode(), digest_size=8).digest(), "little"
    )


def shard_of(key: str, n_shards: int) -> int:
    """Return the stable shard of a trial or session key."""
    return _hash_int(key) % _int(n_shards, "n_shards", 1)


def quote_partner(trial_id: str, candidates: Sequence[str]) -> str | None:
    """Pick a stable partner message among `candidates` (not the trial)."""
    pool = sorted(c for c in candidates if c != trial_id)
    return pool[_hash_int(trial_id) % len(pool)] if pool else None


@dataclass(frozen=True)
class Condition:
    """One observed sequence of a trial.

    Attributes:
        trial_id: Trial.
        transform: Transform name.
        length: Generated tokens in the prefix (natural length when full).
        is_full: The prefix is the whole message.
        n_chars: Characters of the verified text.
        observed: Retokenized ids; None if the transform does not apply.
    """

    trial_id: str
    transform: str
    length: int
    is_full: bool
    n_chars: int
    observed: tuple[int, ...] | None


def build_conditions(
    record: GenRecord,
    decode: Callable[[Sequence[int]], str],
    encode: Callable[[str], Sequence[int]],
    *,
    eos_ids: Iterable[int],
    lengths: Sequence[int],
    include_full: bool,
    transforms: Sequence[str],
    other_text: str | None = None,
) -> list[Condition]:
    """Return a trial's conditions: identity prefixes, transformed messages.

    The identity transform is verified at every prefix length; other
    transforms at the natural length only.

    Args:
        record: Generated message.
        decode: Ids -> recipient text (special tokens dropped).
        encode: Text -> ids (no special tokens added).
        eos_ids: Ids stripped from the end of the generation.
        lengths: Prefix grid in generated tokens.
        include_full: Also verify the whole message.
        transforms: Transform names.
        other_text: Partner message of the quote transforms.

    Returns:
        Conditions in transform, then length order.
    """
    ids = strip_trailing(record.gen_token_ids, eos_ids)
    n = len(ids)
    full_text = decode(ids)
    out: list[Condition] = []
    for name in transforms:
        if name not in TRANSFORMS:
            raise ValueError(f"unknown transform {name!r}")
        if name == IDENTITY:
            for L in prefix_lengths(n, lengths, include_full):
                text = full_text if L == n else decode(ids[:L])
                obs = tuple(int(x) for x in encode(text))
                out.append(
                    Condition(record.trial_id, name, L, L == n, len(text), obs)
                )
            continue
        text = apply_transform(name, full_text, other_text)
        obs = None if text is None else tuple(int(x) for x in encode(text))
        out.append(
            Condition(
                record.trial_id,
                name,
                n,
                True,
                0 if text is None else len(text),
                obs,
            )
        )
    return out


def assign_sequences(
    conditions: Sequence[Condition], temperatures: Sequence[float]
) -> tuple[list[tuple[float, tuple[int, ...]]], list[tuple[int, int] | None]]:
    """Map conditions to the distinct sequences that must be scored.

    Per (trial, transform), the longest observed sequence is scored; a
    shorter one that is its prefix reads its first rows. Sequences are
    shared across conditions with equal (temperature, ids).

    Args:
        conditions: Conditions.
        temperatures: Scoring temperature of each condition.

    Returns:
        (sequences as (temperature, ids), per condition (sequence index,
        rows) or None when the transform does not apply).
    """
    if len(temperatures) != len(conditions):
        raise ValueError("one temperature per condition")
    seqs: list[tuple[float, tuple[int, ...]]] = []
    index: dict[tuple[float, tuple[int, ...]], int] = {}

    def add(key: tuple[float, tuple[int, ...]]) -> int:
        if key not in index:
            index[key] = len(seqs)
            seqs.append(key)
        return index[key]

    groups: dict[tuple[str, str], list[int]] = defaultdict(list)
    for i, c in enumerate(conditions):
        groups[(c.trial_id, c.transform)].append(i)
    refs: list[tuple[int, int] | None] = [None] * len(conditions)
    for members in groups.values():
        ok = [i for i in members if conditions[i].observed is not None]
        if not ok:
            continue
        if len({float(temperatures[i]) for i in ok}) != 1:
            raise ValueError("a trial is scored at one temperature")
        t = float(temperatures[ok[0]])
        base = max((conditions[i].observed for i in ok), key=len)
        b = add((t, base))
        for i in ok:
            obs = conditions[i].observed
            same = base[: len(obs)] == obs
            refs[i] = (b if same else add((t, obs)), len(obs))
    return seqs, refs


def scores_from_prompt_logprobs(
    entries: Sequence[Mapping[str, Mapping[str, Any]] | None],
    n_prefix: int,
    observed: Sequence[int],
    top_k: int,
    real_vocab_size: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Parse vLLM `prompt_logprobs` of `prefix + observed` (ENG §4.1).

    Entry `n_prefix + t` scores observed token t: the actual token plus
    the top-k ids, keyed by the id as a string, `-inf` clamped to -9999.
    The k most probable entries (ties to the lowest id) form the
    candidate list; padded logit rows (`id >= real_vocab_size`) get
    probability 0 (never generated).

    Args:
        entries: `choices[0].prompt_logprobs` of the completion response.
        n_prefix: Prefix length in tokens.
        observed: Observed ids.
        top_k: Candidates per position.
        real_vocab_size: Number of real token ids.

    Returns:
        (p_obs (n,), top_ids (n, k) int64, top_p (n, k)).

    Raises:
        ValueError: Misaligned entries, a missing observed token or fewer
            than `top_k` candidates.
    """
    n = len(observed)
    if len(entries) != n_prefix + n:
        raise ValueError(f"{len(entries)} entries for {n_prefix} + {n} tokens")
    p_obs = np.empty(n)
    top_ids = np.zeros((n, top_k), dtype=np.int64)
    top_lp = np.zeros((n, top_k))
    for t, x in enumerate(observed):
        entry = entries[n_prefix + t]
        if entry is None:
            raise ValueError(f"no logprobs at observed position {t}")
        lp = {int(tok): float(v["logprob"]) for tok, v in entry.items()}
        if int(x) not in lp or len(lp) < top_k:
            raise ValueError(f"position {t}: token {x} or top-{top_k} missing")
        p_obs[t] = math.exp(lp[int(x)])
        best = sorted(lp.items(), key=lambda kv: (-kv[1], kv[0]))[:top_k]
        top_ids[t] = [tok for tok, _ in best]
        top_lp[t] = [v for _, v in best]
    top_p = np.where(top_ids < real_vocab_size, np.exp(top_lp), 0.0)
    return p_obs, top_ids, top_p


def varying_axis(conditions: Mapping[str, Sequence[object]]) -> str | None:
    """Return the one verification-time axis with several values, if any.

    Raises:
        ValueError: An axis is empty or more than one varies.
    """
    empty = [k for k, v in conditions.items() if not v]
    varying = [k for k, v in conditions.items() if len(v) > 1]
    if empty or len(varying) > 1:
        raise ValueError(
            f"one axis at a time: empty {empty}, varying {varying}"
        )
    return varying[0] if varying else None


def check_db_sizes(sizes: Sequence[int]) -> tuple[int, ...]:
    """Return nested DB sizes: strictly increasing, at most 2^32."""
    g = check_grid(sizes, "n_records")
    if g[-1] > 2**32:
        raise ValueError("n_records above 2^32")
    return g


def nested_index(full: DecodeIndex, n: int) -> DecodeIndex:
    """Return the decode index of the first n records of `full`."""
    if not 1 <= n <= full.n_records:
        raise ValueError(f"n={n} outside [1, {full.n_records}]")
    addr = None if full.addresses is None else full.addresses[:n]
    return index_from_chunks(full.base[:, :n].T, full.mask, full.width, addr)


def nested_indexes(
    keys: KeyRing, p: PPWParams, sizes: Sequence[int]
) -> dict[int, DecodeIndex]:
    """Build nested owner DBs `{pi(i) : i < N}` for every N (SCL §4.5).

    Args:
        keys: Owner key ring (`K_R`, `K_P_base`, `K_P_mask`).
        p: Parameters (`K`, `width`, `k_P`).
        sizes: Nested DB sizes.

    Returns:
        N -> decode index; rows are record indices i.
    """
    sizes = check_db_sizes(sizes)
    addr = synthetic_addresses(feistel_tables(keys.K_R), sizes[-1])
    full = decode_index(build_index(addr, keys, p), p)
    return {n: nested_index(full, n) for n in sizes}


def index_nbytes(dix: DecodeIndex) -> int:
    """Return the bytes held by a decode index's arrays."""
    arrays = (dix.base, dix.mask, dix.order, dix.offsets, dix.addresses)
    return int(sum(a.nbytes for a in arrays if a is not None))


def _shared_counts(counts: Sequence[int], n_chunks: int) -> list[int] | None:
    if len(counts) != 1 << n_chunks:
        return None
    out = [0] * (n_chunks + 1)
    for s, c in enumerate(counts):
        out[s.bit_count()] += int(c)
    return out


def decision_fields(
    res: VerificationResult, true_record: int | None, n_chunks: int
) -> dict[str, Any]:
    """Per-trial decision fields of a verification (realverify schema).

    Args:
        res: Verification result (with a private layer).
        true_record: Sender record row; None for controls.
        n_chunks: Codeword chunks K.

    Returns:
        scored, ai/org log p and decisions, private status, record,
        nonces, correctness, misattribution, weighted log B_FA and
        B_conf, competitors by shared chunks, timings in ms.
    """
    priv = res.private
    if priv is None:
        raise ValueError("verification without a private layer")
    d = priv.decision
    auth = priv.status is Status.AUTHENTICATED
    row = None if d is None else d.row
    return {
        "scored": dict(zip("AOP", res.n_slots, strict=True)),
        "ai_logp": res.general.log_p,
        "ai_detect": res.general.accepted,
        "org_logp": None if res.org is None else res.org.log_p,
        "org_detect": None if res.org is None else res.org.accepted,
        "priv_status": priv.status.value,
        "priv_auth": auth,
        "priv_record": row,
        "priv_nonces": None if d is None else list(d.nonces),
        "priv_correct": auth and true_record is not None and row == true_record,
        "misattribution": auth and row != true_record,
        "log_B_FA": None if d is None else d.log_weight + d.log_b_fa,
        "log_B_conf": None if d is None else d.log_weight + d.log_b_conf,
        "competitors": None
        if d is None
        else _shared_counts(d.counts, n_chunks),
        "timings_ms": {k: 1e3 * v for k, v in res.timings},
    }


def tokens_to_accept(
    lengths: Sequence[int], accepted: Sequence[bool], stable: bool = False
) -> float:
    """Return one trial's n_first (or n_stable) over its verified lengths.

    MarkMyWords size: the smallest verified length at which the decision
    is accepted; n_stable: the smallest from which it stays accepted at
    every longer verified length (SCL §5.2). inf if never.
    """
    order = np.argsort(np.asarray(lengths, dtype=np.int64), kind="stable")
    grid = np.asarray(lengths, dtype=np.int64)[order]
    acc = np.asarray(accepted, dtype=bool)[order][None, :]
    return float(tokens_to_detect(grid, acc, stable=stable)[0])


def _groups(
    records: Iterable[Mapping[str, Any]], by: Sequence[str]
) -> list[tuple[tuple, list[Mapping[str, Any]]]]:
    out: dict[tuple, list[Mapping[str, Any]]] = defaultdict(list)
    for r in records:
        out[tuple(r[k] for k in by)].append(r)
    return sorted(out.items(), key=lambda kv: json.dumps(kv[0], default=str))


def _rate(k: int, n: int) -> dict[str, float] | None:
    if not n:
        return None
    est = wilson_ci(k, n)
    return {"value": est.value, "lo": est.lo, "hi": est.hi, "k": k, "n": n}


def _median_log10(values: Iterable[float | None]) -> float | None:
    v = [x for x in values if x is not None]
    return float(np.median(v)) / _LN10 if v else None


def summary_curves(
    records: Sequence[Mapping[str, Any]], by: Sequence[str]
) -> list[dict[str, Any]]:
    """Return per-group decision rates and median p-values (SCL §5.1-5.3).

    Watermarked trials give detection and exact private recovery (Wilson
    95% CIs); controls give false-positive counts with a Clopper-Pearson
    upper bound. Misattributions count every trial.

    Args:
        records: Per-trial records (flat axis fields).
        by: Grouping fields.

    Returns:
        One row per group, sorted by group key.
    """
    rows = []
    for key, rs in _groups(records, by):
        wm = [r for r in rs if r["watermarked"]]
        ctl = [r for r in rs if not r["watermarked"]]
        row: dict[str, Any] = dict(zip(by, key, strict=True))
        row["n_watermarked"], row["n_control"] = len(wm), len(ctl)
        for name, field in WATERMARK_DECISIONS.items():
            row[f"{name}_rate"] = _rate(
                sum(bool(r[field]) for r in wm), len(wm)
            )
        for name, field in NULL_DECISIONS.items():
            k = sum(bool(r[field]) for r in ctl)
            row[f"{name}_fp"] = (
                {"k": k, "n": len(ctl), "cp_upper": cp_upper_bound(k, len(ctl))}
                if ctl
                else None
            )
        row["misattributions"] = sum(bool(r["misattribution"]) for r in rs)
        row["median_log10_p"] = {
            "ai": _median_log10(r["ai_logp"] for r in wm),
            "org": _median_log10(r["org_logp"] for r in wm),
            "private_fa": _median_log10(r["log_B_FA"] for r in wm),
        }
        kappa = [
            sum(r["scored"].values()) / r["n_tokens"]
            for r in wm
            if r["n_tokens"]
        ]
        row["kappa"] = float(np.mean(kappa)) if kappa else None
        rows.append(row)
    return rows


def tokens_to_accept_summary(
    records: Sequence[Mapping[str, Any]],
    by: Sequence[str],
    *,
    stable: bool = False,
    n_boot: int = 2000,
    seed: int = 0,
) -> list[dict[str, Any]]:
    """Return median tokens-to-accept per group and decision (SCL §5.2).

    Watermarked trials only; each trial's curve is its records over
    `length`; medians carry a prompt-cluster bootstrap 95% CI (None with
    fewer than 2 prompts).

    Args:
        records: Per-trial records with `trial`, `length`, `prompt_id`.
        by: Grouping fields (not `length`).
        stable: n_stable instead of n_first.
        n_boot: Bootstrap replicates.
        seed: Bootstrap seed.

    Returns:
        One row per group with a summary per decision.
    """
    if "length" in by:
        raise ValueError("tokens-to-accept groups exclude length")
    rows = []
    wm = [r for r in records if r["watermarked"]]
    for key, rs in _groups(wm, by):
        trials: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
        for r in rs:
            trials[r["trial"]].append(r)
        row: dict[str, Any] = dict(zip(by, key, strict=True))
        row["n_trials"] = len(trials)
        for name, field in WATERMARK_DECISIONS.items():
            vals, clusters = [], []
            for t in sorted(trials):
                curve = trials[t]
                vals.append(
                    tokens_to_accept(
                        [r["length"] for r in curve],
                        [bool(r[field]) for r in curve],
                        stable,
                    )
                )
                clusters.append(curve[0]["prompt_id"])
            if len(set(clusters)) < 2:
                row[name] = {
                    "median": float(np.median(vals)),
                    "lo": None,
                    "hi": None,
                    "frac_never": float(np.isinf(vals).mean()),
                }
                continue
            s = summarize_tokens_to_detect(
                vals, clusters=clusters, n_boot=n_boot, seed=seed
            )
            row[name] = {
                "median": s.median.value,
                "lo": s.median.lo,
                "hi": s.median.hi,
                "frac_never": s.frac_never,
            }
        rows.append(row)
    return rows


def latency_summary(
    records: Sequence[Mapping[str, Any]], by: Sequence[str]
) -> list[dict[str, Any]]:
    """Return p50/p95/p99 verification ms per message and per P slot."""
    rows = []
    for key, rs in _groups(records, by):
        total = np.array([r["timings_ms"]["total"] for r in rs])
        per_slot = np.array(
            [
                r["timings_ms"]["private"] / r["scored"]["P"]
                for r in rs
                if r["scored"]["P"]
            ]
        )
        row: dict[str, Any] = dict(zip(by, key, strict=True))
        row["n"] = len(rs)
        for q in (50, 95, 99):
            row[f"msg_ms_p{q}"] = float(np.percentile(total, q))
            row[f"slot_ms_p{q}"] = (
                float(np.percentile(per_slot, q)) if per_slot.size else None
            )
        rows.append(row)
    return rows


def evidence_from_stats(entropy: object, sum_p2: object) -> np.ndarray:
    """Return d = H - 1 + sum p^2 nats from per-position statistics (§3.1).

    The expected matched-scorer LLR of the race winner; equals
    `evalstats.evidence_per_token(p)` for the distribution p.

    Args:
        entropy: Shannon entropies H (nats), >= 0.
        sum_p2: Collision masses sum_x p(x)^2, in (0, 1].

    Returns:
        float64 evidence of the broadcast shape.
    """
    h = np.asarray(entropy, dtype=np.float64)
    c = np.asarray(sum_p2, dtype=np.float64)
    if not (np.isfinite(h).all() and np.isfinite(c).all()):
        raise ValueError("entropy and sum_p2 must be finite")
    if (h < 0).any() or (c <= 0).any() or (c > 1).any():
        raise ValueError("need H >= 0 and 0 < sum p^2 <= 1")
    return h - 1.0 + c


def _private_share(p: PPWParams) -> float:
    return float(share_fractions(tuple(p.shares))[2])


def required_evidence(
    n_scored: int,
    n_records: int,
    p: PPWParams,
    *,
    c_stat: int = 1,
    scan: bool = False,
) -> float:
    """Return L_req: nats of private evidence the FA bound needs (§3.2).

    `ln(c_stat N 2^k_P / alpha_FA)`, plus `ln(2W)` for a scanned window
    decode with W = number of windows over `n_scored` positions.
    """
    toll = (
        math.log(_int(c_stat, "c_stat", 1))
        + math.log(_int(n_records, "n_records", 1))
        + p.k_P * math.log(2.0)
        - math.log(p.alpha_FA)
    )
    if scan:
        w = len(
            scan_windows(
                _int(n_scored, "n_scored"),
                p.scan_L0,
                p.scan_ratio,
                p.scan_stride_frac,
            )
        )
        if w:
            toll += math.log(2 * w)
    return toll


def _rate_per_token(
    d_bar_P: float, kappa: float, c_v: float, p: PPWParams
) -> float:
    for name, v in (("d_bar_P", d_bar_P), ("kappa", kappa), ("c_v", c_v)):
        if not isinstance(v, Real) or not math.isfinite(v):
            raise ValueError(f"{name}={v!r} must be finite")
    if not 0 < kappa <= 1 or not c_v > 0:
        raise ValueError("need 0 < kappa <= 1 and c_v > 0")
    return _private_share(p) * kappa * d_bar_P / c_v


def predict_tokens_to_accept(
    d_bar_P: float,
    kappa: float,
    c_v: float,
    n_records: int,
    p: PPWParams,
    *,
    c_stat: int = 1,
    scan: bool = False,
    max_tokens: int = 10**6,
) -> float:
    """Return the predicted tokens-to-accept n* (SCL §3.3) [novel].

    The least n >= 1 with `n >= c_v L_req(floor(kappa n)) / (f_P kappa
    d_P)`, found by iterating `n <- ceil(rhs(n))` from 1 (the right side
    is nondecreasing in n, so the iteration reaches the least solution).

    Args:
        d_bar_P: Mean evidence per private slot (nats).
        kappa: Scored fraction of generated positions.
        c_v: Verifier inflation constant.
        n_records: DB size N.
        p: Parameters (`k_P`, `alpha_FA`, shares, scan).
        c_stat: Statistic multiplicity (2 for dual).
        scan: Window weight 2W in L_req.
        max_tokens: Give up (inf) above this length.

    Returns:
        n* in generated tokens; inf if d_bar_P <= 0 or n* > max_tokens.
    """
    rate = _rate_per_token(d_bar_P, kappa, c_v, p)
    if rate <= 0:
        return math.inf
    n = 1
    while True:
        need = required_evidence(
            math.floor(kappa * n), n_records, p, c_stat=c_stat, scan=scan
        )
        nxt = max(1, math.ceil(need / rate))
        if nxt <= n:
            return float(n)
        if nxt > max_tokens:
            return math.inf
        n = nxt


def calibrate_c_v(
    n_obs: float,
    d_bar_P: float,
    kappa: float,
    n_records: int,
    p: PPWParams,
    *,
    c_stat: int = 1,
    scan: bool = False,
) -> float:
    """Return c_v such that the predictor's right side equals n_obs."""
    if not isinstance(n_obs, Real) or not math.isfinite(n_obs) or n_obs < 1:
        raise ValueError(f"n_obs={n_obs!r} must be a finite length >= 1")
    rate = _rate_per_token(d_bar_P, kappa, 1.0, p)
    if rate <= 0:
        raise ValueError("d_bar_P must be > 0")
    need = required_evidence(
        math.floor(kappa * n_obs), n_records, p, c_stat=c_stat, scan=scan
    )
    return n_obs * rate / need


# ---------------------------------------------------------------------------
# Aggregate: expected evidence, law fit, viability verdict, smoke gates
# ---------------------------------------------------------------------------

FORCED_NATS = 0.1  # "forced" positions: H below this (SCL §5.4)
C_STAT = {"dual": 2}  # statistic multiplicity: p_dual = 2 min(p_LR, p_match)
PASS, FAIL, UNDETERMINED = "pass", "fail", "undetermined"
_LN2 = math.log(2.0)


def scored_mask(ids: Sequence[int], h: int) -> np.ndarray:
    """Return the positions the PPW sampler races in one message (§5.4).

    Position t is raced iff t >= h (its context holds no prompt token) and
    its context `ids[t-h:t]` first occurs at t (message-scope dedup, as
    `ppw.sampler.begin_step`). Keys only pick the layer of a raced
    position, so the mask needs no keys.

    Args:
        ids: Generated ids of the message (EOS stripped).
        h: Context width.

    Returns:
        Bool mask of shape (len(ids),).
    """
    h = _int(h, "h", 1)
    seen: set[tuple[int, ...]] = set()
    out = np.zeros(len(ids), dtype=bool)
    for t in range(h, len(ids)):
        ctx = tuple(int(x) for x in ids[t - h : t])
        if ctx not in seen:
            seen.add(ctx)
            out[t] = True
    return out


def message_evidence(
    entropy: object, top_probs: object, scored: object
) -> dict[str, float | int]:
    """Return one message's expected PPW evidence (§3.1, §5.4).

    Per raced position d = H - 1 + sum p^2 of the sampler distribution
    (softmax(logits / T) over real ids). sum p^2 comes from the k largest
    probabilities: the tail adds at most `(1 - sum top) * p_k` per position
    (reported as `c_err_max`), so d is a lower bound within that margin.

    Args:
        entropy: (n,) Shannon entropy (nats) per generated position.
        top_probs: (n, k) the k largest probabilities, descending.
        scored: (n,) bool raced positions (`scored_mask`).

    Returns:
        n_tokens, n_scored and, over raced positions, the sums of H, sum
        p^2 and d, the count with H < FORCED_NATS and c_err_max.

    Raises:
        ValueError: Misaligned shapes.
    """
    ent = np.asarray(entropy, dtype=np.float64)
    top = np.asarray(top_probs, dtype=np.float64)
    mask = np.asarray(scored, dtype=bool)
    n = ent.shape[0]
    if ent.ndim != 1 or top.ndim != 2 or top.shape[0] != n or top.shape[1] < 1:
        raise ValueError("need entropy (n,) and top_probs (n, k >= 1)")
    if mask.shape != (n,):
        raise ValueError("scored must have the shape of entropy")
    ent = np.clip(ent, 0.0, None)
    coll = np.clip(np.square(top).sum(axis=1), np.finfo(np.float64).tiny, 1.0)
    d = evidence_from_stats(ent, coll)
    c_err = np.clip(1.0 - top.sum(axis=1), 0.0, 1.0) * top[:, -1]
    return {
        "n_tokens": int(n),
        "n_scored": int(mask.sum()),
        "sum_H": float(ent[mask].sum()),
        "sum_C": float(coll[mask].sum()),
        "sum_d": float(d[mask].sum()),
        "n_forced": int((ent[mask] < FORCED_NATS).sum()),
        "c_err_max": float(c_err[mask].max()) if mask.any() else 0.0,
    }


def evidence_summary(
    rows: Sequence[Mapping[str, Any]], by: Sequence[str]
) -> list[dict[str, Any]]:
    """Return per-group expected evidence from `message_evidence` rows.

    d_bar = sum d / raced positions (nats; `d_bar_bits` in bits); kappa =
    raced / generated positions; `d_per_token` = kappa d_bar; H_bar,
    C_bar and the forced fraction are over raced positions.

    Args:
        rows: Per-message rows (`message_evidence` fields plus `by`).
        by: Grouping fields.

    Returns:
        One row per group, sorted by group key.
    """
    out = []
    for key, rs in _groups(rows, by):
        n_tok = sum(int(r["n_tokens"]) for r in rs)
        n_sc = sum(int(r["n_scored"]) for r in rs)
        sums = {k: sum(float(r[k]) for r in rs) for k in ("sum_H", "sum_C")}
        sum_d = sum(float(r["sum_d"]) for r in rs)
        row: dict[str, Any] = dict(zip(by, key, strict=True))
        row |= {"n_messages": len(rs), "n_tokens": n_tok, "n_scored": n_sc}
        row["kappa"] = n_sc / n_tok if n_tok else None
        row["d_per_token"] = sum_d / n_tok if n_tok else None
        row["d_bar"] = sum_d / n_sc if n_sc else None
        row["d_bar_bits"] = sum_d / n_sc / _LN2 if n_sc else None
        row["H_bar"] = sums["sum_H"] / n_sc if n_sc else None
        row["C_bar"] = sums["sum_C"] / n_sc if n_sc else None
        row["frac_forced"] = (
            sum(int(r["n_forced"]) for r in rs) / n_sc if n_sc else None
        )
        row["c_err_max"] = max(float(r["c_err_max"]) for r in rs)
        out.append(row)
    return out


def _cell_key(row: Mapping[str, Any]) -> tuple[str, float, str]:
    return (row["model"], float(row["temperature"]), row["content_class"])


def law_fit(
    tta: Sequence[Mapping[str, Any]],
    evidence: Sequence[Mapping[str, Any]],
    p: PPWParams,
    *,
    reference: Mapping[str, Any],
    statistic: str,
    n_records: int,
    scan: bool = False,
    decision: str = "private",
    factor: float = 1.5,
) -> dict[str, Any]:
    """Calibrate the tokens-to-accept law on one cell and predict the rest.

    c_v is set so the predictor (§3.3) returns the reference cell's median
    tokens-to-accept; every other (model, T, class) is predicted from its
    own d_bar and kappa (PREREG S-H1: within a factor 1.5; SCL H1: inside
    the bootstrap CI). A cell whose median is never accepted on its
    lengths is censored: consistent iff the prediction exceeds its
    `max_length` (when given).

    Args:
        tta: `tokens_to_accept_summary` rows (keys model, temperature,
            content_class, statistic, N; optional max_length) of the
            matched scorer at the spec transform and k = 1.
        evidence: `evidence_summary` rows by (model, temperature,
            content_class).
        p: PPW parameters (shares, k_P, alpha_FA, scan).
        reference: model, temperature, content_class of the calibration
            cell (Qwen2.5-0.5B prose at T = 1 in the PREREG).
        statistic: Verifier statistic of the fitted law.
        n_records: DB size N.
        scan: Scanned decoding (adds ln 2W to L_req).
        decision: Decision whose tokens-to-accept is modelled.
        factor: Agreement factor of S-H1.

    Returns:
        status ('fitted' or 'uncalibrated' with a reason), c_v, per-cell
        predictions and the S-H1 status.
    """
    ev = {_cell_key(r): r for r in evidence}
    rows = [
        r for r in tta if r["statistic"] == statistic and r["N"] == n_records
    ]
    ref_key = _cell_key(reference)
    ref = next((r for r in rows if _cell_key(r) == ref_key), None)
    c_stat = C_STAT.get(statistic, 1)
    base = {"statistic": statistic, "N": n_records, "reference": ref_key}
    e_ref = ev.get(ref_key)
    reason = None
    if ref is None or e_ref is None or not e_ref.get("d_bar"):
        reason = "reference cell or its evidence missing"
    elif not math.isfinite(ref[decision]["median"]):
        reason = "reference median never accepted"
    if reason is not None:
        return {**base, "status": "uncalibrated", "reason": reason}
    c_v = calibrate_c_v(
        ref[decision]["median"],
        e_ref["d_bar"],
        e_ref["kappa"],
        n_records,
        p,
        c_stat=c_stat,
        scan=scan,
    )
    cells = []
    for r in rows:
        e = ev.get(_cell_key(r))
        obs = r[decision]
        cell: dict[str, Any] = {
            "model": r["model"],
            "temperature": r["temperature"],
            "content_class": r["content_class"],
            "observed": obs["median"],
            "observed_lo": obs.get("lo"),
            "observed_hi": obs.get("hi"),
            "frac_never": obs.get("frac_never"),
            "d_bar": None if e is None else e["d_bar"],
            "kappa": None if e is None else e["kappa"],
            "predicted": None,
            "is_reference": _cell_key(r) == ref_key,
        }
        if e is not None and e["d_bar"] is not None and e["kappa"]:
            cell["predicted"] = predict_tokens_to_accept(
                e["d_bar"],
                e["kappa"],
                c_v,
                n_records,
                p,
                c_stat=c_stat,
                scan=scan,
            )
        cell |= _agreement(cell, r.get("max_length"), factor)
        cells.append(cell)
    judged = [c for c in cells if not c["is_reference"]]
    finite = [c for c in judged if c["within_factor"] is not None]
    with_ci = [c for c in judged if c["within_ci"] is not None]
    if not finite:
        s_h1 = UNDETERMINED
    else:
        s_h1 = PASS if all(c["within_factor"] for c in finite) else FAIL
    return {
        **base,
        "status": "fitted",
        "c_v": c_v,
        "c_stat": c_stat,
        "cells": cells,
        "n_judged": len(finite),
        "n_within_factor": sum(bool(c["within_factor"]) for c in finite),
        "frac_within_ci": (
            sum(bool(c["within_ci"]) for c in with_ci) / len(with_ci)
            if with_ci
            else None
        ),
        "s_h1": s_h1,
    }


def _agreement(
    cell: Mapping[str, Any], max_length: float | None, factor: float
) -> dict[str, Any]:
    obs, pred = cell["observed"], cell["predicted"]
    out: dict[str, Any] = {
        "ratio": None,
        "within_factor": None,
        "within_ci": None,
        "censored": obs is not None and not math.isfinite(obs),
        "censored_consistent": None,
    }
    if pred is None or obs is None:
        return out
    if out["censored"]:
        if max_length is not None:
            out["censored_consistent"] = pred > max_length
        return out
    if not math.isfinite(pred):
        out["within_factor"] = False
        return out
    out["ratio"] = obs / pred
    out["within_factor"] = 1.0 / factor <= out["ratio"] <= factor
    lo, hi = cell["observed_lo"], cell["observed_hi"]
    if lo is not None and hi is not None:
        out["within_ci"] = lo <= pred <= hi
    return out


def _spec_natural(
    records: Iterable[Mapping[str, Any]], spec: Mapping[str, Any]
) -> list[Mapping[str, Any]]:
    """Natural-length single-message records of the spec arm."""
    return [
        r
        for r in records
        if r["is_full"]
        and r["session_k"] == 1
        and r["transform"] == spec["transform"]
        and r["statistic"] == spec["statistic"]
        and r["N"] == spec["N"]
    ]


def _best_group(
    records: Sequence[Mapping[str, Any]], by: Sequence[str]
) -> list[dict[str, Any]]:
    rows = summary_curves(records, by)
    return [r for r in rows if r["private_rate"] is not None]


def _status_any(rows: Sequence[Mapping[str, Any]], ok: Callable) -> str:
    if not rows:
        return UNDETERMINED
    return PASS if any(ok(r) for r in rows) else FAIL


def viability(
    records: Sequence[Mapping[str, Any]],
    bench: Sequence[Mapping[str, Any]],
    spec: Mapping[str, Any],
    criteria: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    """Return the pre-registered viability verdict (PREREG; SCL §9).

    Primary criteria (all must pass): short-message authentication (a
    model of at least `min_params_b` at the deployment T reaches private
    recovery >= `min_rate` with Wilson lower bound >= `min_lo` on the DM
    class at natural length, spec arm), integrity (no misattribution in
    any record), serving cost (throughput change of `treat` vs `control`
    >= -`max_loss_pct` at every batch >= `min_batch` for models of at
    least `min_params_b`), verification latency (p95 per message of the
    listed statistics at N <= `max_p95_ms`, natural length, scorer
    excluded; optional `models` keeps the cells timed on an idle node).
    Secondary (reported): session fallback, tool calls after the hermes
    path, null false positives.

    Args:
        records: Per-trial verification records of every verify cell.
        bench: Throughput comparisons with model size (`size`), treat,
            control, batch and `throughput_change_pct` {value, lo, hi}.
        spec: Spec arm: N, statistic, transform.
        criteria: Thresholds per criterion (`short_dm`, `integrity`,
            `serving`, `latency`, `session`, `tool_calls`).

    Returns:
        verdict ('viable', 'not_viable' or 'undetermined') and the status
        and evidence of every criterion.
    """
    natural = _spec_natural(records, spec)
    c = criteria
    dm = c["short_dm"]
    dm_rows = _best_group(
        [
            r
            for r in natural
            if r["content_class"] == dm["class"]
            and float(r["temperature"]) == float(dm["temperature"])
            and r["size"] >= dm["min_params_b"]
        ],
        ("model", "size", "temperature"),
    )
    lengths: dict[str, list[int]] = defaultdict(list)
    for r in natural:
        if r["content_class"] == dm["class"] and r["watermarked"]:
            lengths[r["model"]].append(int(r["length"]))
    short = {
        "status": _status_any(
            dm_rows,
            lambda r: (
                r["private_rate"]["value"] >= dm["min_rate"]
                and r["private_rate"]["lo"] >= dm["min_lo"]
            ),
        ),
        "groups": [
            {k: r[k] for k in ("model", "size", "temperature", "private_rate")}
            for r in dm_rows
        ],
        "natural_length": {
            m: {
                "median": float(np.median(v)),
                "p75": float(np.percentile(v, 75)),
            }
            for m, v in sorted(lengths.items())
        },
    }
    n_mis = sum(bool(r["misattribution"]) for r in records)
    integrity = {
        "status": UNDETERMINED
        if not records
        else (PASS if n_mis <= c["integrity"]["max_misattributions"] else FAIL),
        "misattributions": n_mis,
        "n_records": len(records),
    }
    sv = c["serving"]
    comps = [
        b
        for b in bench
        if b["treat"] == sv["treat"]
        and b["control"] == sv["control"]
        and b["batch"] >= sv["min_batch"]
        and b["size"] >= sv["min_params_b"]
        and b.get("throughput_change_pct") is not None
    ]
    serving = {
        "status": UNDETERMINED
        if not comps
        else (
            PASS
            if all(
                b["throughput_change_pct"]["value"] >= -sv["max_loss_pct"]
                for b in comps
            )
            else FAIL
        ),
        "comparisons": comps,
    }
    lat = c["latency"]
    timed = [
        r
        for r in records
        if r["is_full"]
        and r["session_k"] == 1
        and r["transform"] == IDENTITY
        and r["N"] == lat["N"]
        and r["statistic"] in lat["statistics"]
        and (not lat.get("models") or r["model"] in lat["models"])
    ]
    p95 = {
        s: float(
            np.percentile(
                [
                    r["timings_ms"]["total"]
                    for r in timed
                    if r["statistic"] == s
                ],
                95,
            )
        )
        for s in sorted({r["statistic"] for r in timed})
    }
    latency = {
        "status": UNDETERMINED
        if not p95
        else (PASS if max(p95.values()) <= lat["max_p95_ms"] else FAIL),
        "p95_ms": p95,
        "n": len(timed),
    }
    primary = {
        "short_dm": short,
        "integrity": integrity,
        "serving": serving,
        "latency": latency,
    }
    states = {v["status"] for v in primary.values()}
    verdict = (
        "not_viable"
        if FAIL in states
        else ("viable" if states == {PASS} else UNDETERMINED)
    )
    return {
        "verdict": verdict,
        "primary": primary,
        "secondary": _secondary(records, natural, spec, c),
    }


def _secondary(
    records: Sequence[Mapping[str, Any]],
    natural: Sequence[Mapping[str, Any]],
    spec: Mapping[str, Any],
    c: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    ss = c["session"]
    sess = _best_group(
        [
            r
            for r in records
            if r["session_k"] == ss["k"]
            and r["content_class"] == ss["class"]
            and r["statistic"] == spec["statistic"]
            and r["N"] == spec["N"]
        ],
        ("model", "temperature", "nonce_scope"),
    )
    rates = [r["private_rate"]["value"] for r in sess]
    if not rates:
        s_status = UNDETERMINED
    elif max(rates) >= ss["pass_rate"]:
        s_status = PASS
    elif max(rates) < ss["fail_rate"]:
        s_status = FAIL
    else:
        s_status = "intermediate"
    tc = c["tool_calls"]
    tool = _best_group(
        [
            r
            for r in records
            if r["is_full"]
            and r["session_k"] == 1
            and r["content_class"] == tc["class"]
            and r["transform"] == tc["transform"]
            and r["statistic"] == spec["statistic"]
            and r["N"] == spec["N"]
            and r["size"] >= tc["min_params_b"]
        ],
        ("model", "temperature"),
    )
    keep = ("model", "temperature", "private_rate")
    nulls = summary_curves([r for r in natural if not r["watermarked"]], ())
    return {
        "session": {
            "status": s_status,
            "groups": [
                {**{k: r[k] for k in keep}, "nonce_scope": r["nonce_scope"]}
                for r in sess
            ],
        },
        "tool_calls": {
            "status": _status_any(
                tool, lambda r: r["private_rate"]["value"] >= tc["min_rate"]
            ),
            "groups": [{k: r[k] for k in keep} for r in tool],
        },
        "null_false_positives": {
            k: nulls[0][f"{k}_fp"] if nulls else None for k in NULL_DECISIONS
        },
    }


def check_gates(
    records: Sequence[Mapping[str, Any]], gates: Sequence[Mapping[str, Any]]
) -> list[dict[str, Any]]:
    """Evaluate smoke gates on natural-length single-message records.

    A gate selects records by `statistic`, `classes` and `watermarked`
    (default True) and checks the rate of one decision (`ai`, `org`,
    `private`; for controls the acceptance fields of `NULL_DECISIONS`)
    against `min_rate` / `max_rate`; decision `misattribution` counts
    over every record. A gate with no selected record fails.

    Args:
        records: Per-trial verification records.
        gates: Gate specs with a `name`.

    Returns:
        One result per gate: name, n, k, rate, passed.
    """
    out = []
    for g in gates:
        if g["decision"] == "misattribution":
            sel, field = list(records), "misattribution"
        else:
            wm = bool(g.get("watermarked", True))
            table = WATERMARK_DECISIONS if wm else NULL_DECISIONS
            field = table[g["decision"]]
            sel = [
                r
                for r in records
                if r["is_full"]
                and r["session_k"] == 1
                and r["transform"] == IDENTITY
                and r["watermarked"] == wm
                and (
                    g.get("statistic") is None
                    or r["statistic"] == g["statistic"]
                )
                and (not g.get("classes") or r["content_class"] in g["classes"])
            ]
        k = sum(bool(r[field]) for r in sel)
        rate = k / len(sel) if sel else None
        ok = rate is not None
        if ok and g.get("min_rate") is not None:
            ok = rate >= g["min_rate"]
        if ok and g.get("max_rate") is not None:
            ok = rate <= g["max_rate"]
        out.append(
            {
                "name": g["name"],
                "n": len(sel),
                "k": k,
                "rate": rate,
                "passed": ok,
            }
        )
    return out
