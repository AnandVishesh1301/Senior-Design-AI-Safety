"""PPW parameters: one frozen, validated dataclass (spec §13)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from numbers import Real
from typing import Literal

CODEWORD_BITS = 48
ADDRESS_BITS = 32
ORG_PAYLOAD_BITS = 56
PRF_NAMES = ("splitmix", "aes")
NONCE_SCOPES = ("message", "session")


def share_fractions(shares: tuple[Real, ...]) -> tuple[Fraction, ...]:
    """Return shares as exact rationals of their shortest decimal form.

    Raises unless there are 3 finite, non-negative shares summing to
    exactly 1.
    """
    if len(shares) != 3:
        raise ValueError(f"shares must have 3 entries, got {shares}")
    for s in shares:
        if not isinstance(s, Real) or isinstance(s, bool):
            raise TypeError(f"share must be a real number, got {s!r}")
        if not math.isfinite(s) or s < 0:
            raise ValueError(f"shares must be finite and >= 0: {s}")
    fr = tuple(Fraction(str(s)) for s in shares)
    if sum(fr) != 1:
        raise ValueError(f"shares must sum to exactly 1, got {sum(fr)}")
    return fr


@lru_cache(maxsize=64)
def layer_thresholds(shares: tuple[Real, ...]) -> tuple[int, int]:
    """Return integer thresholds (t_A, t_O) on the 64-bit layer hash (§4.2).

    `t_A = floor(f_A 2^64)` and `t_O = floor((f_A + f_O) 2^64)`; a hash
    `z` maps to A if `z < t_A`, else O if `z < t_O`, else P.
    """
    f_a, f_o, _ = share_fractions(tuple(shares))
    return math.floor(f_a * 2**64), math.floor((f_a + f_o) * 2**64)


@dataclass(frozen=True)
class PPWParams:
    """Every PPW knob (draft defaults; variants via `dataclasses.replace`).

    Shares are read as exact rationals from their shortest decimal form
    (`Fraction(str(x))`), so 0.2 means 1/5. Variants: `K, width` = 3x16
    (default) or 4x12; shares (0.2, 0.2, 0.6) with `k_P=4` for the
    60%-private variant.

    Attributes:
        h: Context width in generated tokens.
        shares: (f_A, f_O, f_P) layer shares; must sum to exactly 1.
        K: Number of codeword chunks.
        width: Chunk width in bits (`K * width == 48`).
        k_P: Private nonce bits per message (or session).
        k_O: Org nonce bits per message (shared-key and member modes).
        B: Clip of the likelihood statistic.
        match_top: Race-match candidate set size before adding x_t.
        match_p_cap: Probability whose logit caps the match weights.
        alpha_A: General-layer level.
        alpha_O: Org level (shared key and member service).
        alpha_FA: Private foreign-text false-attribution level.
        alpha_conf: Private within-owner record-confusion level.
        alpha_likely: Level of the non-authoritative LIKELY status.
        scan_L0: Shortest scan window, in scored positions.
        scan_ratio: Ratio between consecutive scan window lengths.
        scan_stride_frac: Window stride is `floor(L / scan_stride_frac)`.
        hmm_switch: HMM state switch probability per token.
        hmm_post: Posterior needed to retain a token.
        hmm_trim: Tokens trimmed at internal authority boundaries.
        prf: Uniform expansion: two-level SplitMix64 or AES-128.
        epochs_searched: Org epochs a verifier searches.
        nonce_scope: Private nonce and dedup scope.
        entropy_floor: Skip embedding when H(p) is below this (nats).
        max_prob_cap: Skip embedding when max p is at least this.
        org_token_chunks: Chunks of the 56-bit org-token payload.
        org_token_width: Bits per org-token chunk.
        org_token_candidates: Payloads list-decoded per text.
    """

    h: int = 2
    shares: tuple[float, float, float] = (0.25, 0.25, 0.50)
    K: int = 3
    width: int = 16
    k_P: int = 8
    k_O: int = 4
    B: float = 8.0
    match_top: int = 64
    match_p_cap: float = 0.9
    alpha_A: float = 1e-3
    alpha_O: float = 1e-6
    alpha_FA: float = 1e-9
    alpha_conf: float = 1e-6
    alpha_likely: float = 1e-3
    scan_L0: int = 32
    scan_ratio: float = 1.5
    scan_stride_frac: int = 4
    hmm_switch: float = 0.02
    hmm_post: float = 0.9
    hmm_trim: int = 6
    prf: Literal["splitmix", "aes"] = "splitmix"
    epochs_searched: int = 1
    nonce_scope: Literal["message", "session"] = "message"
    entropy_floor: float | None = None
    max_prob_cap: float | None = None
    org_token_chunks: int = 4
    org_token_width: int = 14
    org_token_candidates: int = 64

    def __post_init__(self) -> None:
        object.__setattr__(self, "shares", tuple(self.shares))
        ints = {
            "h": (1, 255),
            "K": (1, CODEWORD_BITS),
            "width": (1, 32),
            "k_P": (0, 16),
            "k_O": (0, 32),
            "match_top": (1, None),
            "scan_L0": (1, None),
            "scan_stride_frac": (1, None),
            "hmm_trim": (0, None),
            "epochs_searched": (1, None),
            "org_token_chunks": (1, ORG_PAYLOAD_BITS),
            "org_token_width": (1, 32),
            "org_token_candidates": (1, None),
        }
        for name, (lo, hi) in ints.items():
            v = getattr(self, name)
            if not isinstance(v, int) or isinstance(v, bool):
                raise TypeError(f"{name} must be int, got {v!r}")
            if v < lo or (hi is not None and v > hi):
                raise ValueError(f"{name}={v} outside [{lo}, {hi}]")
        if self.K * self.width != CODEWORD_BITS:
            raise ValueError(
                f"K*width must be {CODEWORD_BITS}, got {self.K}x{self.width}"
            )
        if self.org_token_chunks * self.org_token_width != ORG_PAYLOAD_BITS:
            raise ValueError(
                f"org_token_chunks*org_token_width must be {ORG_PAYLOAD_BITS}"
            )
        share_fractions(self.shares)
        for name in ("match_p_cap", "hmm_switch", "hmm_post"):
            v = self._real(name)
            if not 0.0 < v < 1.0:
                raise ValueError(f"{name}={v} must be in (0, 1)")
        alphas = (
            "alpha_A",
            "alpha_O",
            "alpha_FA",
            "alpha_conf",
            "alpha_likely",
        )
        for name in alphas:
            v = self._real(name)
            if not 0.0 < v <= 1.0:
                raise ValueError(f"{name}={v} must be in (0, 1]")
        if not self._real("B") > 0.0:
            raise ValueError(f"B={self.B} must be > 0")
        if not self._real("scan_ratio") > 1.0:
            raise ValueError(f"scan_ratio={self.scan_ratio} must be > 1")
        if self.prf not in PRF_NAMES:
            raise ValueError(f"prf={self.prf!r} not in {PRF_NAMES}")
        if self.nonce_scope not in NONCE_SCOPES:
            raise ValueError(f"nonce_scope={self.nonce_scope!r}")
        if self.entropy_floor is not None and self._real("entropy_floor") < 0:
            raise ValueError("entropy_floor must be >= 0")
        if self.max_prob_cap is not None:
            v = self._real("max_prob_cap")
            if not 0.0 < v <= 1.0:
                raise ValueError(f"max_prob_cap={v} must be in (0, 1]")

    def _real(self, name: str) -> float:
        v = getattr(self, name)
        if not isinstance(v, Real) or isinstance(v, bool):
            raise TypeError(f"{name} must be a real number, got {v!r}")
        if not math.isfinite(v):
            raise ValueError(f"{name} must be finite, got {v}")
        return float(v)

    @property
    def layer_thresholds(self) -> tuple[int, int]:
        """The integer layer thresholds (t_A, t_O) of `shares`."""
        return layer_thresholds(self.shares)
