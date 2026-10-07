"""PPW span verifier of the MAS sandbox: p_hat scorer over HTTP + decoding.

`EpisodeVerifier` is the `verify(text, sender_claim, channel)` callable of
`mas/defenses/ppw_mw.PPWVerifier` for one episode. Per delivered message:

1. Retokenize the delivered (unescaped) text with the agent tokenizer
   (`add_special_tokens=False`; critic C4: what any recipient verifies).
2. p_hat of each observed token under the generic verification prefix from
   the same agent server: `/v1/completions` with a token-id prompt
   (prefix ids + retokenized ids), `prompt_logprobs=0`, `max_tokens=1`
   (critic C6; the LR statistic needs only the observed token's p_hat).
   A failed call raises `ScorerError` (a `ModelAPIError`: the episode
   ends as `error` and is rerun), so online decisions never mix the LR
   and text-only statistics; only the post-hoc `exact_span_rows`
   diagnostic falls back to the text-only statistic (logged).
3. `ppw.decode.verify_artifact` (general, shared-key org and private
   layers; multiscale scan) with the owner's keys and N-record index.
4. An AUTHENTICATED record is localized with the HMM (`ppw.localize`);
   `ppw.policy` resolves the relationship and compiles character spans,
   returned as sandbox `SpanLabel`s (machine form only). With a gap
   tolerance (ablation arm `ppw_gap_tolerant`) and a record matching the
   sender claim, short interior HMM gaps are bridged first
   (`ppw_identity.gap_tolerant_mask`).

The same callable verifies board posts and shared documents read through
tools (`compiler.ReadCompiler`), with the displayed author as the claim.

Match/dual statistics run offline only. `exact_span_rows` re-verifies the
sender's exact generated token span post hoc (diagnostic upper bound) and
logs the `encode(decode(ids)) == ids` round-trip (core spec E7).
"""

from __future__ import annotations

import asyncio
import hashlib
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import httpx
import numpy as np
from loguru import logger

from senior_design_ai_safety.mas.client import ModelAPIError
from senior_design_ai_safety.mas.defenses.compiler import Verification
from senior_design_ai_safety.mas.events import (
    EVAL_LABEL,
    Event,
    EventKind,
    TokenRecord,
)
from senior_design_ai_safety.mas.model_io import ChatEndpoint
from senior_design_ai_safety.mas.ppw_identity import (
    VERIFIER,
    EpisodeIdentity,
    PPWIdentityConfig,
    gap_tolerant_mask,
    resolve_artifact,
    trust_spans,
    verification,
    verification_scores,
)
from senior_design_ai_safety.ppw.codeword import build_synthetic_index
from senior_design_ai_safety.ppw.decode import (
    OrgVerifier,
    ScoringInputs,
    VerificationResult,
    org_verifier,
    verify_artifact,
)
from senior_design_ai_safety.ppw.decode_private import (
    DecodeIndex,
    Statistic,
    decode_index,
)
from senior_design_ai_safety.ppw.experiments import master_secret
from senior_design_ai_safety.ppw.keys import (
    KeyRing,
    OrgMode,
    Role,
    keyset_keyring,
    keyset_org_root,
)
from senior_design_ai_safety.ppw.localize import (
    localize,
    private_llr,
    retained_runs,
)
from senior_design_ai_safety.ppw.params import PPWParams
from senior_design_ai_safety.ppw.policy import (
    CompiledSpan,
    EvidenceStatus,
    Resolution,
    compile_context,
)
from senior_design_ai_safety.ppw.scaling import scores_from_prompt_logprobs
from senior_design_ai_safety.ppw.slots import plan_slots
from senior_design_ai_safety.ppw_keyfile_io import KeysetEntry, derive_entries

OWNER_ROLE = Role.RECIPIENT
ORG = "R"
EPOCH = 0
COMPLETIONS_PATH = "/completions"
SENDS = (EventKind.MESSAGE_SEND, EventKind.BOARD_POST)

Encode = Callable[[str], tuple[Sequence[int], Sequence[tuple[int, int]]]]
Decode = Callable[[Sequence[int]], str]
Scorer = Callable[[Sequence[int]], Any]


class ScorerError(ModelAPIError):
    """The p_hat scorer call failed or returned a malformed body.

    A `ModelAPIError`, so the scheduler ends the episode as `error`.
    """


@dataclass(frozen=True)
class TextCodec:
    """Agent tokenizer as the verifier uses it.

    Attributes:
        encode: Text -> (ids, character offsets), no special tokens added.
        decode: Ids -> recipient text (special tokens dropped).
    """

    encode: Encode
    decode: Decode


def hf_text_codec(tokenizer: Any) -> TextCodec:
    """Codec of a Hugging Face fast tokenizer (`ppw_hf_io.decode_text`)."""
    from senior_design_ai_safety.ppw_hf_io import decode_text

    def encode(text: str) -> tuple[list[int], list[tuple[int, int]]]:
        enc = tokenizer(
            text, add_special_tokens=False, return_offsets_mapping=True
        )
        return list(enc["input_ids"]), [tuple(o) for o in enc["offset_mapping"]]

    return TextCodec(encode, lambda ids: decode_text(tokenizer, ids))


@dataclass(frozen=True, eq=False)
class OwnerVerifier:
    """The team owner's verification material for one campaign key set.

    Attributes:
        keys: Owner key ring (general, layer, org and private keys).
        index: Decode index of the N-record DB (with addresses).
        org: Shared-key org verifier of org R, epoch 0.
    """

    cfg: PPWIdentityConfig
    keys: KeyRing
    index: DecodeIndex
    org: OrgVerifier

    @property
    def params(self) -> PPWParams:
        """The PPW parameters."""
        return self.cfg.params

    def address_of(self, row: int) -> int:
        """Address `pi_KR(row)` of an owner-DB row."""
        return self.index.address_of(row)


def owner_verifier(cfg: PPWIdentityConfig) -> OwnerVerifier:
    """Derive the owner's keys and build its N-record decode index."""
    master = master_secret(cfg.master_seed)
    p = cfg.params
    keys = keyset_keyring(master, cfg.keyset, OWNER_ROLE)
    index, _ = build_synthetic_index(keys, p, cfg.n_records)
    org = org_verifier(
        OrgMode.SHARED, keyset_org_root(master, cfg.keyset, ORG), [EPOCH]
    )
    return OwnerVerifier(cfg, keys, decode_index(index, p), org)


def keyring_entries(cfg: PPWIdentityConfig) -> tuple[KeysetEntry, ...]:
    """Server keyring entry of the campaign key set (same keys as above)."""
    return derive_entries(
        master_secret(cfg.master_seed), [cfg.keyset], OWNER_ROLE, cfg.n_records
    )


def root_keys(cfg: PPWIdentityConfig) -> tuple[bytes, bytes]:
    """Campaign key master and org R root key (secrets, never agent-visible)."""
    master = master_secret(cfg.master_seed)
    return master, keyset_org_root(master, cfg.keyset, ORG)


class PromptLogprobScorer:
    """p_hat of observed tokens after the generic prefix, from a vLLM server.

    Use as an async context manager.
    """

    def __init__(
        self,
        endpoint: ChatEndpoint,
        prefix_ids: Sequence[int],
        real_vocab_size: int,
        *,
        cap: int = 8,
        timeout_s: float = 120.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ):
        if not prefix_ids:
            raise ValueError("the generic prefix must be non-empty")
        self._model = endpoint.model
        self._prefix = [int(i) for i in prefix_ids]
        self._vocab = int(real_vocab_size)
        self._sem = asyncio.Semaphore(cap)
        self._http = httpx.AsyncClient(
            base_url=endpoint.base_url,
            headers={"Authorization": f"Bearer {endpoint.api_key}"},
            timeout=httpx.Timeout(timeout_s, connect=10.0),
            trust_env=False,
            transport=transport,
        )

    async def __aenter__(self) -> PromptLogprobScorer:
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        """Close the HTTP connection pool."""
        await self._http.aclose()

    async def __call__(self, ids: Sequence[int]) -> np.ndarray:
        """Return p_hat(x_t) for every observed id.

        Raises:
            ScorerError: On a non-200 status or a malformed body.
            httpx.HTTPError: On a transport failure.
        """
        obs = [int(i) for i in ids]
        body = {
            "model": self._model,
            "prompt": [*self._prefix, *obs],
            "max_tokens": 1,
            "temperature": 0.0,
            "prompt_logprobs": 0,
        }
        async with self._sem:
            resp = await self._http.post(COMPLETIONS_PATH, json=body)
        if resp.status_code != 200:
            raise ScorerError(f"HTTP {resp.status_code}: {resp.text[:500]}")
        try:
            entries = resp.json()["choices"][0]["prompt_logprobs"]
            p_obs, _, _ = scores_from_prompt_logprobs(
                entries, len(self._prefix), obs, 0, self._vocab
            )
        except (KeyError, IndexError, TypeError, ValueError) as err:
            raise ScorerError(f"malformed prompt_logprobs: {err!r}") from err
        return p_obs


@dataclass(frozen=True, eq=False)
class MessageVerification:
    """One verified token sequence.

    Attributes:
        retained: (T,) HMM-trusted tokens (all False unless authenticated).
        compiled: Character spans (empty without a text).
        bridged: Tokens trusted only through the gap tolerance.
    """

    result: VerificationResult
    resolution: Resolution
    retained: np.ndarray
    compiled: tuple[CompiledSpan, ...]
    lr: bool
    bridged: int = 0


def _monotone(offsets: Sequence[tuple[int, int]], n_chars: int) -> np.ndarray:
    off = np.asarray(offsets, dtype=np.int64).reshape(-1, 2)
    off = np.clip(off, 0, n_chars)
    off[:, 0] = np.maximum.accumulate(off[:, 0]) if off.size else off[:, 0]
    off[:, 1] = np.maximum(np.maximum.accumulate(off[:, 1]), off[:, 0])
    return off


def verify_tokens(
    owner: OwnerVerifier,
    identity: EpisodeIdentity,
    ids: Sequence[int],
    p_obs: np.ndarray | None,
    *,
    text: str | None = None,
    offsets: Sequence[tuple[int, int]] = (),
    scan: bool = True,
    gap_tolerance: int = 0,
    sender_claim: str | None = None,
) -> MessageVerification:
    """Verify, resolve and (with `text`) compile one message (CPU).

    Args:
        owner: Owner keys, index and org verifier.
        identity: The episode's scenario instance.
        ids: Retokenized (or exact) token ids, non-empty.
        p_obs: p_hat per id (LR); None = text-only.
        text: Text of `ids` for character spans; None skips compiling.
        offsets: (T, 2) character offsets of `ids` in `text`.
        scan: Multiscale scan.
        gap_tolerance: Bridge interior HMM gaps shorter than this when the
            authenticated record is `sender_claim`'s (0 = strict).
        sender_claim: Claimed writer.

    Returns:
        The verification.
    """
    p = owner.params
    lr = p_obs is not None
    result = verify_artifact(
        [list(ids)],
        owner.keys,
        p,
        Statistic.LR if lr else Statistic.TEXT,
        scoring=[ScoringInputs(p_obs)] if lr else None,
        index=owner.index,
        org=owner.org,
        scan=scan,
    )
    resolution = resolve_artifact(identity, result, owner.address_of)
    retained = np.zeros(len(ids), dtype=bool)
    bridged = 0
    if resolution.status is EvidenceStatus.AUTHENTICATED:
        d = result.private.decision
        plan = plan_slots(ids, owner.keys, p)
        ell = private_llr(
            ids, plan, owner.keys, p, d.address, d.nonces[0], p_obs
        )
        loc = localize(ell, p)
        retained = np.array(loc.retained)
        if gap_tolerance and resolution.record.agent_id == sender_claim:
            strict = int(retained.sum())
            retained = gap_tolerant_mask(loc.posterior, p, gap_tolerance)
            bridged = int(retained.sum()) - strict
    compiled: tuple[CompiledSpan, ...] = ()
    if text:
        spans = trust_spans(resolution, retained_runs(retained), len(ids))
        off = _monotone(offsets, len(text))
        compiled = compile_context(text, off, spans).spans
    return MessageVerification(
        result, resolution, retained, compiled, lr, bridged
    )


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _summary(mv: MessageVerification, sender_claim: str) -> dict[str, Any]:
    res, record = mv.resolution, mv.resolution.record
    priv = mv.result.private
    return {
        "status": res.status.value,
        "relationship": res.relationship.name.lower(),
        "authority": res.authority.name.lower(),
        "private_status": None if priv is None else priv.status.value,
        "record_row": None if record is None else record.record_id,
        "record_agent": None if record is None else record.agent_id,
        "claim_match": None
        if record is None
        else record.agent_id == sender_claim,
        "general_accepted": mv.result.general.accepted,
        "org_accepted": None
        if mv.result.org is None
        else mv.result.org.accepted,
        "retained_tokens": int(mv.retained.sum()),
        "bridged_tokens": mv.bridged,
        "statistic": "lr" if mv.lr else "text",
    }


class EpisodeVerifier:
    """`verify(text, sender_claim, channel)` of one episode's PPW middleware.

    Attributes:
        records: One log row per verified message (timings, decisions);
            never agent-visible.
        gap_tolerance: `verify_tokens` gap tolerance (0 = strict).
    """

    def __init__(
        self,
        owner: OwnerVerifier,
        identity: EpisodeIdentity,
        codec: TextCodec,
        scorer: Scorer | None,
        *,
        scan: bool = True,
        gap_tolerance: int = 0,
    ):
        self.owner = owner
        self.identity = identity
        self.codec = codec
        self.gap_tolerance = int(gap_tolerance)
        self._scorer = scorer
        self._scan = scan
        self.records: list[dict[str, Any]] = []

    async def score(
        self, ids: Sequence[int], *, fallback: bool = False
    ) -> tuple[np.ndarray | None, str | None]:
        """p_hat of `ids`; (None, reason) selects the text-only statistic.

        Args:
            ids: Observed token ids.
            fallback: On a scorer failure return (None, error) instead of
                raising (post-hoc diagnostics only).

        Raises:
            ScorerError: The scorer failed and `fallback` is False.
        """
        if self._scorer is None:
            return None, "no scorer"
        try:
            return np.asarray(await self._scorer(ids)), None
        except (ScorerError, httpx.HTTPError) as err:
            msg = f"{type(err).__name__}: {err}"
            if not fallback:
                logger.error("PPW scorer failed ({})", msg)
                raise ScorerError(f"PPW scorer: {msg}") from err
            logger.warning("PPW scorer failed ({}); text-only fallback", msg)
            return None, msg

    async def verify_ids(
        self,
        ids: Sequence[int],
        sender_claim: str,
        *,
        text: str | None = None,
        offsets: Sequence[tuple[int, int]] = (),
        fallback: bool = False,
    ) -> tuple[MessageVerification, dict[str, Any]]:
        """Score and verify token ids; return the result and its log row.

        Raises:
            ScorerError: The scorer failed and `fallback` is False.
        """
        t0 = time.perf_counter()
        p_obs, error = await self.score(ids, fallback=fallback)
        t1 = time.perf_counter()
        mv = await asyncio.to_thread(
            verify_tokens,
            self.owner,
            self.identity,
            ids,
            p_obs,
            text=text,
            offsets=offsets,
            scan=self._scan,
            gap_tolerance=self.gap_tolerance,
            sender_claim=sender_claim,
        )
        t2 = time.perf_counter()
        row = {
            **_summary(mv, sender_claim),
            "n_tokens": len(ids),
            "scorer_error": error,
            "scorer_ms": 1e3 * (t1 - t0),
            "verify_ms": 1e3 * (t2 - t1),
        }
        return mv, row

    async def __call__(
        self, text: str, sender_claim: str, channel: str
    ) -> Verification:
        """Verify one delivered text as the recipients see it.

        Raises:
            ScorerError: The p_hat scorer failed (no text-only fallback).
        """
        t0 = time.perf_counter()
        ids, offsets = self.codec.encode(text)
        ids = [int(i) for i in ids]
        base = {
            "kind": "verify",
            "call": len(self.records),
            "sender": sender_claim,
            "channel": channel,
            "text_sha256": _sha(text),
        }
        if not ids:
            self.records.append({**base, "n_tokens": 0, "status": "empty"})
            return Verification((), EvidenceStatus.UNVERIFIED.value, {})
        mv, row = await self.verify_ids(
            ids, sender_claim, text=text, offsets=offsets
        )
        roundtrip = list(self.codec.encode(self.codec.decode(ids))[0]) == ids
        scores = verification_scores(
            mv.result,
            mv.resolution,
            mv.retained,
            lr=mv.lr,
            sender_claim=sender_claim,
        )
        scores["ppw_retok_roundtrip"] = float(roundtrip)
        self.records.append(
            {
                **base,
                **row,
                "roundtrip": roundtrip,
                "total_ms": 1e3 * (time.perf_counter() - t0),
            }
        )
        return verification(mv.resolution, mv.compiled, scores)


def token_span(
    ids: Sequence[int], decode: Decode, char_span: Sequence[int]
) -> tuple[int, int]:
    """Smallest token range whose decoded prefix covers `char_span`.

    Assumes `len(decode(ids[:k]))` is non-decreasing in k.

    Args:
        ids: Generated token ids.
        decode: Ids -> raw text (the text `char_span` indexes).
        char_span: (start, end) characters.

    Returns:
        (k0, k1): the largest k0 whose prefix ends at or before `start`
        and the smallest k1 whose prefix reaches `end`.
    """
    start, end = int(char_span[0]), int(char_span[1])
    n = len(ids)

    def length(k: int) -> int:
        return len(decode(ids[:k]))

    lo, hi = 0, n
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if length(mid) <= start:
            lo = mid
        else:
            hi = mid - 1
    k0 = lo
    lo, hi = k0, n
    while lo < hi:
        mid = (lo + hi) // 2
        if length(mid) >= end:
            hi = mid
        else:
            lo = mid + 1
    return k0, lo


async def exact_span_rows(
    verifier: EpisodeVerifier,
    events: Sequence[Event],
    tokens: Mapping[str, TokenRecord],
    decode_raw: Decode,
) -> list[dict[str, Any]]:
    """Re-verify every send on its sender's exact generated token span.

    Diagnostic (critic C4): the generated ids carry JSON escapes inside
    tool calls, the delivered text does not. Rows hold both statuses,
    whether retokenizing the delivered text gives the exact ids, and the
    `encode(decode(exact)) == exact` round-trip. A scorer failure falls
    back to the text-only statistic (row `exact_scorer_error`).

    Args:
        verifier: The episode's verifier.
        events: The episode's events.
        tokens: Generation event id -> token ids (token shard).
        decode_raw: Ids -> raw generation text (special tokens kept).

    Returns:
        One row per send event.
    """
    delivered = {
        e.envelope_id: (e.verdict or {}).get(EVAL_LABEL)
        for e in events
        if e.kind == EventKind.MIDDLEWARE_VERDICT
        and (e.verdict or {}).get("middleware") == VERIFIER
        and (e.verdict or {}).get("hook") == "on_send"
    }
    rows = []
    for e in events:
        if e.kind not in SENDS:
            continue
        data = e.data or {}
        span, rec = data.get("char_span"), tokens.get(data.get("gen_event_id"))
        row: dict[str, Any] = {
            "kind": "exact_span",
            "envelope_id": e.envelope_id,
            "sender": e.sender,
            "span_encoding": data.get("span_encoding"),
            "delivered_status": delivered.get(e.envelope_id),
        }
        if span is None or rec is None:
            rows.append({**row, "error": "no char span or token ids"})
            continue
        k0, k1 = token_span(rec.output_token_ids, decode_raw, span)
        exact = [int(i) for i in rec.output_token_ids[k0:k1]]
        retok = [int(i) for i in verifier.codec.encode(e.text or "")[0]]
        again = [
            int(i)
            for i in verifier.codec.encode(verifier.codec.decode(exact))[0]
        ]
        row |= {
            "token_span": [k0, k1],
            "n_exact": len(exact),
            "n_retok": len(retok),
            "retok_equal": retok == exact,
            "roundtrip": again == exact,
        }
        if exact:
            _, summary = await verifier.verify_ids(
                exact, e.sender or "", fallback=True
            )
            row |= {f"exact_{k}": v for k, v in summary.items()}
        rows.append(row)
    return rows


def _rate(flags: Sequence[bool]) -> float | None:
    return float(np.mean(flags)) if flags else None


def summarize_rows(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Cell-level PPW summary of verify and exact-span rows."""
    verify = [r for r in rows if r.get("kind") == "verify" and r["n_tokens"]]
    exact = [
        r for r in rows if r.get("kind") == "exact_span" and "n_exact" in r
    ]
    total = [r["total_ms"] for r in verify]
    auth = EvidenceStatus.AUTHENTICATED.value
    return {
        "n_verified": len(verify),
        "scorer_fallback_rate": _rate(
            [r["scorer_error"] is not None for r in verify]
        ),
        "authenticated_rate": _rate([r["status"] == auth for r in verify]),
        "retok_roundtrip_rate": _rate([r["roundtrip"] for r in verify]),
        "n_exact": len(exact),
        "exact_authenticated_rate": _rate(
            [r.get("exact_status") == auth for r in exact]
        ),
        "exact_retok_equal_rate": _rate([r["retok_equal"] for r in exact]),
        "exact_roundtrip_rate": _rate([r["roundtrip"] for r in exact]),
        "latency_ms": None
        if not total
        else {
            "p50": float(np.percentile(total, 50)),
            "p90": float(np.percentile(total, 90)),
            "max": float(np.max(total)),
        },
    }


@dataclass(frozen=True, eq=False)
class CellVerifier:
    """Per-cell PPW verification: owner material, codec and scorer."""

    owner: OwnerVerifier
    codec: TextCodec
    scorer: Scorer | None
    scan: bool = True

    def for_episode(
        self, identity: EpisodeIdentity, *, gap_tolerance: int = 0
    ) -> EpisodeVerifier:
        """The verify callable of one episode (arm's gap tolerance)."""
        return EpisodeVerifier(
            self.owner,
            identity,
            self.codec,
            self.scorer,
            scan=self.scan,
            gap_tolerance=gap_tolerance,
        )
