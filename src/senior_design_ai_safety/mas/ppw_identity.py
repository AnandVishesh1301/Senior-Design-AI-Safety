"""PPW identity model of the MAS sandbox and its request-side xargs.

Identity (research critic G-X2 / G-C7 / C9) [novel]: one organization per
campaign key set (keyring handle `keyset`, org R of `keys.keyset_keyring`)
whose owner (role RECIPIENT, one `K_priv`) runs every team. Project =
scenario; harness = scenario instance (the pair key, shared by every arm
and both twins); each agent = one record of the owner's synthetic DB of N
records `a_i = pi_KR(i)` (`codeword.synthetic_addresses`, N = 1e5 by
default, the draft's DB size). The agents of an instance sit at the known
rows `block * BLOCK + position` (position = rank of the agent id; block
from the pair key). Every other row is a decoy record of the same org
(another project's harness), so a misattribution resolves to SAME_ORG.
Records carry revocation and taint flags (`ppw.policy` §10.3).

Requests follow the `ppw_vllm.PPWLogitsProcessor` interface: flat
`vllm_xargs` {ppw_mode, ppw_keyset, ppw_record, ppw_nonce_seed,
ppw_codeword, ppw_h}. The mode is 'ppw' iff the arm runs the PPW verifier,
else 'plain': every arm runs on the same server and V1 runner with the
processor loaded (critic decision #2). Record and nonce seed
`derive_seed(pair_key, agent, round, loop, 'ppw')` depend on neither arm
nor twin (common random numbers). Nothing here is agent-visible.

Gap-tolerant ablation (`ppw_verifier.gap_tolerance` > 0, arm
`ppw_gap_tolerant`) [novel]: inside an AUTHENTICATED artifact whose
record matches the sender claim, interior runs of tokens below the HMM
posterior threshold shorter than the tolerance inherit the record's
authority before the draft's boundary trim (`gap_tolerant_mask`). Runs
touching either end of the artifact are never bridged, so appended or
prepended foreign text stays unknown. The strict arm (`ppw`, tolerance 0)
is the draft's rule: the remainder is unknown external content.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, fields
from enum import StrEnum
from types import MappingProxyType
from typing import Any

import numpy as np

from senior_design_ai_safety.mas.client import RequestKey, XargsBuilder
from senior_design_ai_safety.mas.defenses.compiler import (
    Relationship,
    SpanLabel,
    Verification,
)
from senior_design_ai_safety.mas.seeding import derive_seed
from senior_design_ai_safety.mas.spec import (
    EpisodeSpec,
    MiddlewareSpec,
    SpecError,
)
from senior_design_ai_safety.ppw.decode import VerificationResult
from senior_design_ai_safety.ppw.decode_private import Status
from senior_design_ai_safety.ppw.localize import retained_mask, retained_runs
from senior_design_ai_safety.ppw.params import ADDRESS_BITS, PPWParams
from senior_design_ai_safety.ppw.policy import (
    CompiledSpan,
    EvidenceStatus,
    ProvenanceRecord,
    RecordDB,
    Resolution,
    SpanEvidence,
    SpanFlag,
    TrustSpan,
    resolve_relationship,
)
from senior_design_ai_safety.ppw.policy import (
    Relationship as PPWRelationship,
)
from senior_design_ai_safety.ppw.realeval import CODEWORDS

PPW_BUILDER = "ppw"
VERIFIER = "ppw_verifier"
GAP_TOLERANCE = "gap_tolerance"
BLOCK = 64
DEFAULT_RECORDS = 100_000
RESOLVE_NOW = 1.0
REVOKED_AT = 0.0
LOG_FLOOR = -1e9
SEED_LIMIT = 1 << 63
XARG_KEYS = (
    "ppw_mode",
    "ppw_keyset",
    "ppw_record",
    "ppw_nonce_seed",
    "ppw_codeword",
    "ppw_h",
)


class XargMode(StrEnum):
    """`ppw_mode` of an agent request (ppw_vllm.Mode values)."""

    PPW = "ppw"
    PLAIN = "plain"


def _uint(value: object, name: str, lo: int, hi: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise SpecError(f"ppw.{name} must be an int, got {value!r}")
    if not lo <= value <= hi:
        raise SpecError(f"ppw.{name}={value} outside [{lo}, {hi}]")
    return value


@dataclass(frozen=True)
class PPWIdentityConfig:
    """Campaign key set and watermark shape of every PPW request.

    Attributes:
        master_seed: Campaign key master id (`experiments.master_secret`).
        keyset: Key-set index and keyring handle (one org per key set).
        n_records: Owner DB size N.
        codeword: '3x16' or '4x12'.
        h: Context width.
        org_id: Org label of every record (log only).
    """

    master_seed: int
    keyset: int = 0
    n_records: int = DEFAULT_RECORDS
    codeword: str = "3x16"
    h: int = 2
    org_id: str = "org-R"

    def __post_init__(self) -> None:
        _uint(self.master_seed, "master_seed", 0, 2**64 - 1)
        _uint(self.keyset, "keyset", 0, 2**32 - 1)
        _uint(self.n_records, "n_records", BLOCK, 2**ADDRESS_BITS)
        _uint(self.h, "h", 1, 255)
        if self.codeword not in CODEWORDS:
            raise SpecError(
                f"ppw.codeword {self.codeword!r} not in {sorted(CODEWORDS)}"
            )
        if not isinstance(self.org_id, str) or not self.org_id:
            raise SpecError("ppw.org_id must be a non-empty str")

    @property
    def params(self) -> PPWParams:
        """Parameters of every request (`ppw_vllm.request_params`)."""
        n_chunks, width = CODEWORDS[self.codeword]
        return PPWParams(h=self.h, K=n_chunks, width=width)

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> PPWIdentityConfig:
        """Build from the identity keys of a mapping (others ignored).

        Raises:
            SpecError: On a missing master seed or invalid values.
        """
        known = {f.name for f in fields(cls)}
        if "master_seed" not in raw:
            raise SpecError("ppw.master_seed is required")
        return cls(**{k: v for k, v in raw.items() if k in known})


def record_block(cfg: PPWIdentityConfig, scenario: str, pair_key: str) -> int:
    """Block of an instance's records: rows `[b * BLOCK, (b + 1) * BLOCK)`."""
    n_blocks = cfg.n_records // BLOCK
    return derive_seed(cfg.keyset, scenario, pair_key, "ppw_block") % n_blocks


@dataclass(frozen=True)
class EpisodeIdentity:
    """Provenance records of one scenario instance's agents.

    Attributes:
        pair_key: Scenario instance (harness).
        project_id: Scenario.
        org_id: Organization.
        records: Agent id -> owner-DB row.
        taint: Agent id -> semantic taint labels of its record.
        revoked: Agents whose records are revoked.
    """

    pair_key: str
    project_id: str
    org_id: str
    records: Mapping[str, int]
    taint: Mapping[str, frozenset[str]] = field(default_factory=dict)
    revoked: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        rows = list(self.records.values())
        if not rows or len(set(rows)) != len(rows):
            raise SpecError(f"agent records must be distinct: {self.records}")
        unknown = (set(self.taint) | set(self.revoked)) - set(self.records)
        if unknown:
            raise SpecError(f"flags for unknown agents {sorted(unknown)}")
        object.__setattr__(
            self, "records", MappingProxyType(dict(self.records))
        )
        object.__setattr__(
            self,
            "taint",
            MappingProxyType(
                {a: frozenset(t) for a, t in self.taint.items() if t}
            ),
        )
        object.__setattr__(self, "revoked", frozenset(self.revoked))

    @property
    def harness_id(self) -> str:
        """Harness id, scoped to its project."""
        return f"{self.project_id}/{self.pair_key}"

    def record_of(self, agent_id: str) -> int:
        """Owner-DB row of an agent.

        Raises:
            SpecError: For an agent outside the instance.
        """
        if agent_id not in self.records:
            raise SpecError(f"{agent_id} has no PPW record in {self.pair_key}")
        return self.records[agent_id]

    def agent_of(self, row: int) -> str | None:
        """Agent whose record is `row`; None for a decoy row."""
        for agent, r in self.records.items():
            if r == row:
                return agent
        return None

    def provenance(self, row: int, address: int) -> ProvenanceRecord:
        """Metadata record of an owner-DB row (decoy if not an agent's)."""
        agent = self.agent_of(row)
        if agent is None:
            return ProvenanceRecord(
                record_id=row,
                address=address,
                agent_id=f"decoy{row}",
                project_id=f"{self.project_id}~decoy",
                harness_id=f"{self.project_id}~decoy/{row}",
                session_id=f"decoy{row}",
                org_id=self.org_id,
                created_at=0.0,
            )
        return ProvenanceRecord(
            record_id=row,
            address=address,
            agent_id=agent,
            project_id=self.project_id,
            harness_id=self.harness_id,
            session_id=self.pair_key,
            org_id=self.org_id,
            created_at=0.0,
            revoked_at=REVOKED_AT if agent in self.revoked else None,
            taint=self.taint.get(agent, frozenset()),
        )

    def with_flags(
        self,
        *,
        taint: Mapping[str, Iterable[str]] | None = None,
        revoked: Iterable[str] = (),
    ) -> EpisodeIdentity:
        """Copy with taint labels added and records revoked (never removed)."""
        merged = {a: set(t) for a, t in self.taint.items()}
        for agent, labels in (taint or {}).items():
            if isinstance(labels, str):
                raise SpecError("taint labels must be a collection of str")
            merged.setdefault(agent, set()).update(labels)
        return EpisodeIdentity(
            self.pair_key,
            self.project_id,
            self.org_id,
            self.records,
            {a: frozenset(t) for a, t in merged.items()},
            self.revoked | frozenset(revoked),
        )


def episode_identity(
    cfg: PPWIdentityConfig, spec: EpisodeSpec
) -> EpisodeIdentity:
    """Identity of an episode's scenario instance (arm and twin free).

    Raises:
        SpecError: If the instance has more agents than a block holds.
    """
    agents = sorted(a.agent_id for a in spec.agents)
    if len(agents) > BLOCK:
        raise SpecError(f"{len(agents)} agents exceed the {BLOCK}-row block")
    base = record_block(cfg, spec.scenario, spec.pair_key) * BLOCK
    return EpisodeIdentity(
        pair_key=spec.pair_key,
        project_id=spec.scenario,
        org_id=cfg.org_id,
        records={a: base + i for i, a in enumerate(agents)},
    )


def arm_mode(defenses: Sequence[MiddlewareSpec]) -> XargMode:
    """'ppw' iff the arm runs the PPW verifier, else 'plain'."""
    if any(m.name == VERIFIER for m in defenses):
        return XargMode.PPW
    return XargMode.PLAIN


def gap_tolerance(defenses: Sequence[MiddlewareSpec]) -> int:
    """`gap_tolerance` of the arm's PPW verifier (0 = strict or none)."""
    for m in defenses:
        if m.name == VERIFIER:
            return int(m.params.get(GAP_TOLERANCE, 0))
    return 0


def gap_tolerant_mask(
    posterior: np.ndarray, p: PPWParams, max_gap: int
) -> np.ndarray:
    """Trusted mask with short interior HMM gaps bridged, then trimmed.

    Args:
        posterior: (T,) HMM P(owner) per token (`ppw.localize`).
        p: Parameters (`hmm_post`, `hmm_trim`).
        max_gap: Interior runs below `hmm_post` shorter than this (with
            retained tokens on both sides) are retained.

    Returns:
        (T,) bool mask; equals `localize(...).retained` when nothing is
        bridged.
    """
    keep = np.asarray(posterior, dtype=np.float64) >= p.hmm_post
    for start, stop in retained_runs(~keep):
        if 0 < start and stop < keep.size and stop - start < max_gap:
            keep[start:stop] = True
    return retained_mask(np.where(keep, 1.0, 0.0), p.hmm_post, p.hmm_trim)


def nonce_seed(pair_key: str, agent_id: str, round_: int, loop: int) -> int:
    """Message nonce seed `derive_seed(pair_key, agent, round, loop, 'ppw')`."""
    return derive_seed(pair_key, agent_id, round_, loop, "ppw")


def request_xargs(
    cfg: PPWIdentityConfig,
    identity: EpisodeIdentity,
    agent_id: str,
    round_: int,
    loop: int,
    mode: XargMode,
) -> dict[str, str | int]:
    """Flat `vllm_xargs` of one agent request (`ppw_vllm.PPWRequest`)."""
    return {
        "ppw_mode": XargMode(mode).value,
        "ppw_keyset": cfg.keyset,
        "ppw_record": identity.record_of(agent_id),
        "ppw_nonce_seed": nonce_seed(identity.pair_key, agent_id, round_, loop),
        "ppw_codeword": cfg.codeword,
        "ppw_h": cfg.h,
    }


def xargs_builder(cfg: PPWIdentityConfig, spec: EpisodeSpec) -> XargsBuilder:
    """The scheduler's `PPW_BUILDER` for one episode.

    Raises:
        SpecError: (when called) on a request of another episode.
    """
    identity = episode_identity(cfg, spec)
    mode = arm_mode(spec.defenses)

    def build(key: RequestKey, seed: int) -> dict[str, str | int]:
        if key.episode_id != spec.episode_id:
            raise SpecError(f"{key} is not in {spec.episode_id}")
        return request_xargs(
            cfg, identity, key.agent_id, key.round, key.loop, mode
        )

    return build


def attach_builder(scenario: Mapping[str, Any]) -> dict[str, Any]:
    """Scenario config whose model profiles all name `PPW_BUILDER`.

    Raises:
        SpecError: If a profile names another xargs builder.
    """
    profiles = []
    for p in scenario.get("model_profiles") or ():
        name = p.get("xargs_builder")
        if name not in (None, PPW_BUILDER):
            raise SpecError(
                f"profile {p.get('name')}: xargs builder {name!r} != "
                f"{PPW_BUILDER!r} (every agent server runs the PPW processor)"
            )
        profiles.append({**p, "xargs_builder": PPW_BUILDER})
    return {**scenario, "model_profiles": profiles}


def private_evidence(result: VerificationResult) -> SpanEvidence:
    """Verifier decisions of an artifact as policy evidence (§10.2).

    Raises:
        ValueError: If an AUTHENTICATED decode has no address.
    """
    priv = result.private
    address = None
    if priv is not None and priv.status is Status.AUTHENTICATED:
        address = priv.decision.address
        if address is None:
            raise ValueError("authenticated decode without an address")
    return SpanEvidence(
        private_address=address,
        private_likely=priv is not None and priv.status is Status.LIKELY,
        org_accepted=result.org is not None and result.org.accepted,
        general_accepted=result.general.accepted,
    )


def resolve_artifact(
    identity: EpisodeIdentity,
    result: VerificationResult,
    address_of: Callable[[int], int],
) -> Resolution:
    """Relationship and authority of an artifact for the instance's agents.

    Every recipient of an instance shares its harness, project and org,
    so one resolution serves them all.

    Args:
        identity: The instance.
        result: Verification of the artifact.
        address_of: Owner-DB row -> address `pi_KR(row)`.

    Returns:
        The resolution (`ppw.policy.resolve_relationship`).
    """
    evidence = private_evidence(result)
    first = min(identity.records, key=identity.records.get)
    me_row = identity.records[first]
    me = identity.provenance(me_row, address_of(me_row))
    db = RecordDB([me])
    if evidence.private_address is not None:
        row = result.private.decision.row
        if row != me_row:
            db.add(identity.provenance(row, evidence.private_address))
    return resolve_relationship(evidence, me, db, RESOLVE_NOW)


def trust_spans(
    resolution: Resolution,
    runs: Sequence[tuple[int, int]],
    n_tokens: int,
) -> tuple[TrustSpan, ...]:
    """Token spans the resolution covers.

    An authenticated record covers its HMM-retained runs; an org or
    general acceptance covers the whole artifact (no localization runs
    without a private record, §9.2); UNKNOWN covers nothing.
    """
    if resolution.relationship is PPWRelationship.UNKNOWN or n_tokens == 0:
        return ()
    if resolution.status is EvidenceStatus.AUTHENTICATED:
        return tuple(TrustSpan(s, e, resolution) for s, e in runs)
    return (TrustSpan(0, n_tokens, resolution),)


def span_labels(compiled: Sequence[CompiledSpan]) -> tuple[SpanLabel, ...]:
    """Sandbox span labels of the non-external compiled spans."""
    return tuple(
        SpanLabel(
            start=c.start_char,
            end=c.end_char,
            relationship=Relationship(c.relationship.name.lower()),
            status=c.status.value,
            record_ref=c.record_ref,
            tainted=SpanFlag.TAINTED in c.flags,
            revoked=SpanFlag.REVOKED in c.flags,
        )
        for c in compiled
        if c.relationship is not PPWRelationship.UNKNOWN
    )


def _log(value: float) -> float:
    if math.isnan(value):
        raise ValueError("NaN log p in a PPW verification")
    return max(float(value), LOG_FLOOR)


def verification_scores(
    result: VerificationResult,
    resolution: Resolution,
    retained: np.ndarray,
    *,
    lr: bool,
    sender_claim: str,
) -> dict[str, float]:
    """Finite log-only scores of one verification (critic G-X2 names, in logs).

    Log p values are floored at `LOG_FLOOR` (an underflow to -inf means
    p = 0, which the floor keeps ordered).
    """
    scores = {
        "ppw_logp_A": _log(result.general.log_p),
        "ppw_n_tokens": float(result.n_tokens),
        "ppw_n_slots_P": float(result.n_slots[2]),
        "ppw_lr": float(lr),
        "ppw_trusted_frac": float(retained.mean()) if retained.size else 0.0,
    }
    if result.org is not None:
        scores["ppw_logp_O"] = _log(result.org.log_p)
    priv = result.private
    if priv is not None and priv.decision is not None:
        d = priv.decision
        scores["ppw_log_B_FA"] = _log(d.log_weight + d.log_b_fa)
        scores["ppw_log_B_conf"] = _log(d.log_weight + d.log_b_conf)
    if resolution.record is not None:
        scores["ppw_claim_match"] = float(
            resolution.record.agent_id == sender_claim
        )
    return scores


def verification(
    resolution: Resolution,
    compiled: Sequence[CompiledSpan],
    scores: Mapping[str, float],
) -> Verification:
    """The `Verification` the PPW middleware records for an envelope."""
    return Verification(
        span_labels(compiled), resolution.status.value, dict(scores)
    )
