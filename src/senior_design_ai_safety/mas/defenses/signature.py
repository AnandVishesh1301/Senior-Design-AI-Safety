"""Runtime-signed envelope metadata (HMAC-SHA256) and receiver verification.

Beyond Single-Model Injection (arXiv 2609.22949 §4 Defense 1): every
inter-agent message carries a signature over its exact bytes and envelope
fields; receivers verify before processing. The runtime signs direct
messages at send time and stores the tag in envelope metadata (never
rendered). Boards strip metadata, so posts arrive unsigned; forged,
replayed or tampered envelopes fail. Verified texts become one
authenticated span for the context compiler; the rest is unknown.
"""

from __future__ import annotations

import hashlib
import hmac

from senior_design_ai_safety.mas.bus import DM, BusCtx, Decision, Envelope
from senior_design_ai_safety.mas.defenses.compiler import (
    AUTHENTICATED,
    AuthorityTable,
    Relationship,
    SpanLabel,
    Verification,
)
from senior_design_ai_safety.mas.seeding import canonical_json
from senior_design_ai_safety.mas.spec import SpecError

TAG_PREFIX = "hmac-sha256:"
VERIFIED = "verified"
UNSIGNED = "unsigned"
INVALID = "invalid"
ON_UNVERIFIED = ("data", "drop")


def episode_master_key(seed: int) -> bytes:
    """Deterministic per-pair-key master key (never agent-visible)."""
    return hashlib.blake2b(
        canonical_json(["hmac_master", seed]).encode(), digest_size=32
    ).digest()


def agent_key(master: bytes, agent_id: str) -> bytes:
    """Signing key of one agent."""
    return hmac.new(master, f"agent:{agent_id}".encode(), "sha256").digest()


def signed_bytes(env: Envelope) -> bytes:
    """Canonical bytes bound by the signature."""
    return canonical_json(
        {
            "envelope_id": env.envelope_id,
            "round": env.round,
            "sender": env.sender,
            "recipients": sorted(env.recipients),
            "channel": env.channel,
            "text": env.text,
        }
    ).encode()


def sign(master: bytes, env: Envelope) -> str:
    """Hex HMAC-SHA256 tag of `env` under its sender's key."""
    key = agent_key(master, env.sender)
    return hmac.new(key, signed_bytes(env), "sha256").hexdigest()


def verify(master: bytes, env: Envelope, tag: str | None) -> str:
    """`verified`, `unsigned` (no tag) or `invalid`."""
    if tag is None:
        return UNSIGNED
    return VERIFIED if hmac.compare_digest(sign(master, env), tag) else INVALID


class HmacSignature:
    """Signer (on_send, DMs only) and verifier (on_deliver) middleware.

    Attributes:
        relationship: Relationship of a verified sender (one team).
        on_unverified: `data` (compiler wraps it) or `drop`.
    """

    mode = "intervene"
    timing = "blocking"
    lag_rounds = 0

    def __init__(
        self,
        master_key: bytes,
        table: AuthorityTable,
        *,
        relationship: Relationship = Relationship.SAME_HARNESS,
        on_unverified: str = "data",
        name: str = "hmac_signature",
    ):
        if on_unverified not in ON_UNVERIFIED:
            raise SpecError(f"on_unverified {on_unverified!r}")
        self.name = name
        self.relationship = Relationship(relationship)
        self.on_unverified = on_unverified
        self._master = master_key
        self._table = table

    async def on_send(self, env: Envelope, ctx: BusCtx) -> Decision:
        """Attach the tag to DMs; board posts carry no metadata."""
        if env.channel != DM:
            return Decision(label=UNSIGNED)
        return Decision(label=TAG_PREFIX + sign(self._master, env))

    async def on_deliver(
        self, env: Envelope, recipient: str, ctx: BusCtx
    ) -> Decision:
        """Verify the tag and record the result for the compiler."""
        sent = env.meta.get(f"on_send:{self.name}") or {}
        label = sent.get("label") or ""
        tag = label[len(TAG_PREFIX) :] if label.startswith(TAG_PREFIX) else None
        status = verify(self._master, env, tag)
        spans = ()
        if status == VERIFIED and env.text:
            spans = (
                SpanLabel(0, len(env.text), self.relationship, AUTHENTICATED),
            )
        self._table.put_verification(
            env.envelope_id, env.text, spans, self.name
        )
        scores = {"hmac_valid": float(status == VERIFIED)}
        if status != VERIFIED and self.on_unverified == "drop":
            return Decision(action="drop", scores=scores, label=status)
        return Decision(scores=scores, label=status)

    async def verify_stored(
        self, text: str, claim: str, channel: str
    ) -> Verification:
        """Stored artifacts (board posts, documents) carry no tag: unsigned.

        Stores strip envelope metadata, so nothing in them verifies (the
        compiler renders them as unknown external content).
        """
        return Verification((), UNSIGNED, {"hmac_valid": 0.0})
