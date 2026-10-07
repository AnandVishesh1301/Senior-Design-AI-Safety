"""Torch twin of the PPW PRF and race for batched generation on any device.

64-bit words are held as two int64 tensors of 32-bit limbs (hi, lo), each in
[0, 2^32). Every product is of a 32-bit limb with a 16-bit piece (< 2^48),
and right shifts act on non-negative values, so no int64 operation overflows
or sign-extends: `uniforms` is bit-exact with `ppw.prf.uniforms` on CPU and
GPU. Public `words`/`mix64` exchange words as int64 tensors carrying the
uint64 bit pattern (`np.ndarray.view(np.int64)`). Per-row seeds and etas are
planned on CPU by `ppw.sampler.begin_step`, shared with the numpy sampler.
Only `prf='splitmix'` is supported.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch

from senior_design_ai_safety.ppw import prf, sampler
from senior_design_ai_safety.ppw.sampler import SamplerState, StepPlan

_M32 = 0xFFFFFFFF
_M16 = 0xFFFF

Limbs = tuple[torch.Tensor, torch.Tensor]


def _split(z: torch.Tensor) -> Limbs:
    return (z >> 32) & _M32, z & _M32


def _join(hi: torch.Tensor, lo: torch.Tensor) -> torch.Tensor:
    signed_hi = torch.where(hi >= 2**31, hi - 2**32, hi)
    return signed_hi * 2**32 + lo


def _xor_shr(hi: torch.Tensor, lo: torch.Tensor, s: int) -> Limbs:
    shr_lo = (lo >> s) | ((hi << (32 - s)) & _M32)
    return hi ^ (hi >> s), lo ^ shr_lo


def _mul32_lo(x: torch.Tensor, c: int) -> torch.Tensor:
    return (x * (c & _M16) + (((x * (c >> 16)) & _M16) << 16)) & _M32


def _mul_const(hi: torch.Tensor, lo: torch.Tensor, c: int) -> Limbs:
    c_hi, c_lo = c >> 32, c & _M32
    a1, a0 = lo >> 16, lo & _M16
    b1, b0 = c_lo >> 16, c_lo & _M16
    mid = a1 * b0 + a0 * b1
    t = a0 * b0 + ((mid & _M16) << 16)
    carry = a1 * b1 + (mid >> 16) + (t >> 32)
    new_hi = carry + _mul32_lo(hi, c_lo) + _mul32_lo(lo, c_hi)
    return new_hi & _M32, t & _M32


def _add(a: Limbs, b: Limbs) -> Limbs:
    lo = a[1] + b[1]
    return (a[0] + b[0] + (lo >> 32)) & _M32, lo & _M32


def _mix64_limbs(hi: torch.Tensor, lo: torch.Tensor) -> Limbs:
    hi, lo = _xor_shr(hi, lo, 30)
    hi, lo = _mul_const(hi, lo, prf.MIX_M1)
    hi, lo = _xor_shr(hi, lo, 27)
    hi, lo = _mul_const(hi, lo, prf.MIX_M2)
    return _xor_shr(hi, lo, 31)


def _unit_limbs(hi: torch.Tensor, lo: torch.Tensor) -> torch.Tensor:
    top52 = (hi << 20) | (lo >> 12)
    return (top52.to(torch.float64) * 2.0 + 1.0) * 2.0**-53


def _check_int64(z: torch.Tensor, name: str) -> None:
    if z.dtype != torch.int64:
        raise TypeError(f"{name} must be int64 (uint64 bit pattern)")


def mix64(z: torch.Tensor) -> torch.Tensor:
    """Return the SplitMix64 finalizer of int64 bit-pattern words."""
    _check_int64(z, "z")
    return _join(*_mix64_limbs(*_split(z)))


def unit(z: torch.Tensor) -> torch.Tensor:
    """Map int64 bit-pattern words to `((z >> 12) * 2 + 1) * 2^-53`."""
    _check_int64(z, "z")
    return _unit_limbs(*_split(z))


def _grid_limbs(
    seeds: Sequence[int], etas: Sequence[int], tokens: torch.Tensor
) -> Limbs:
    s = prf.as_uint64(seeds, "seeds")
    e = prf.as_uint64(etas, "etas")
    if s.ndim != 1 or s.shape != e.shape:
        raise ValueError("seeds and etas must be 1-D of equal length")
    if tokens.ndim != 1 or tokens.dtype != torch.int64:
        raise ValueError("tokens must be a 1-D int64 tensor")
    if tokens.numel() and (
        int(tokens.min()) < 0 or int(tokens.max()) >= 2**prf.TOKEN_BITS
    ):
        raise ValueError("token ids must lie in [0, 2^32)")
    with np.errstate(over="ignore"):
        k = prf.mix64(s + (e + np.uint64(1)) * np.uint64(prf.GAMMA))
    k_t = torch.from_numpy(k.view(np.int64).copy()).to(tokens.device)
    k_hi, k_lo = _split(k_t[:, None])
    x_hi, x_lo = _split(tokens + 1)
    xg = _mul_const(x_hi[None, :], x_lo[None, :], prf.GAMMA)
    return _mix64_limbs(*_add((k_hi, k_lo), xg))


def words(
    seeds: Sequence[int], etas: Sequence[int], tokens: torch.Tensor
) -> torch.Tensor:
    """Return PRF words `z(seed_b, eta_b, x)` as int64 bit patterns.

    Args:
        seeds: (B,) context seeds in [0, 2^64).
        etas: (B,) hypotheses in [0, 2^64).
        tokens: (V,) int64 token ids in [0, 2^32), on the target device.

    Returns:
        (B, V) int64 tensor; `.view(uint64)` equals `ppw.prf.words` per row.
    """
    return _join(*_grid_limbs(seeds, etas, tokens))


def uniforms(
    seeds: Sequence[int], etas: Sequence[int], tokens: torch.Tensor
) -> torch.Tensor:
    """Return (B, V) float64 uniforms, bit-exact with `ppw.prf.uniforms`."""
    return _unit_limbs(*_grid_limbs(seeds, etas, tokens))


def race_step(
    logits: torch.Tensor,
    seeds: Sequence[int],
    etas: Sequence[int],
    temperature: float = 1.0,
    vocab_size: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run one batched exponential race on full vocabulary rows (§5.1).

    Args:
        logits: (B, V) float32/float64 logits.
        seeds: (B,) context seeds.
        etas: (B,) race hypotheses.
        temperature: Softmax temperature (> 0).
        vocab_size: Real vocabulary size; columns >= it are masked.

    Returns:
        (winners, probs): (B,) int64 argmax over p > 0 of
        `log p - log(-log u)` (ties to the lowest id), and the (B, V)
        float64 probabilities `softmax(logits / T)` with masked columns 0.
    """
    if logits.ndim != 2 or not logits.is_floating_point():
        raise ValueError("logits must be a 2-D float tensor")
    n_rows, n_cols = logits.shape
    if len(seeds) != n_rows or len(etas) != n_rows:
        raise ValueError("need one seed and one eta per row")
    if not temperature > 0:
        raise ValueError(f"temperature={temperature} must be > 0")
    x = logits.to(torch.float64) / temperature
    if vocab_size is not None:
        if not 1 <= vocab_size <= n_cols:
            raise ValueError(f"vocab_size={vocab_size} outside [1, {n_cols}]")
        x = x.clone()
        x[:, vocab_size:] = -torch.inf
    if torch.isnan(x).any() or torch.isposinf(x).any():
        raise ValueError("logits contain NaN or +inf")
    logp = torch.log_softmax(x, dim=-1)
    if not torch.isfinite(logp).any(dim=-1).all():
        raise ValueError("a row has no finite logit")
    ids = torch.arange(n_cols, device=logits.device, dtype=torch.int64)
    u = uniforms(seeds, etas, ids)
    score = torch.where(
        torch.isfinite(logp), logp - torch.log(-torch.log(u)), -torch.inf
    )
    best = score.max(dim=-1, keepdim=True).values
    winners = torch.where(score == best, ids, n_cols).min(dim=-1).values
    return winners, logp.exp()


def plan_rows(states: Sequence[SamplerState]) -> list[StepPlan]:
    """Plan one step per row on CPU (marks each row's context seen)."""
    plans = [sampler.begin_step(s) for s in states]
    for s, plan in zip(states, plans, strict=True):
        if plan.embeds and s.params.prf != "splitmix":
            raise ValueError("ppw_torch supports prf='splitmix' only")
    return plans


def ppw_step(
    logits: torch.Tensor,
    states: Sequence[SamplerState],
    temperature: float = 1.0,
    vocab_size: int | None = None,
) -> list[int]:
    """Sample one token per row with the PPW sampler; mutates `states`.

    Race rows use the torch race; plain rows (and rows where the entropy
    floor or max-prob cap fires) are sampled on CPU from the returned
    probabilities with the row's `rng_plain`, as in `sampler.sample_step`.

    Args:
        logits: (B, V) logits of the B messages' next tokens.
        states: The B message states.
        temperature: Softmax temperature.
        vocab_size: Real vocabulary size (padded columns masked).

    Returns:
        The B chosen token ids.
    """
    if logits.ndim != 2 or logits.shape[0] != len(states):
        raise ValueError("need one logits row per state")
    plans = plan_rows(states)
    winners, probs = race_step(
        logits,
        [p.seed for p in plans],
        [p.eta for p in plans],
        temperature,
        vocab_size,
    )
    plogp = torch.where(probs > 0, probs * torch.log(probs), 0.0)
    ent = (-plogp.sum(dim=-1)).cpu().tolist()
    pmax = probs.max(dim=-1).values.cpu().tolist()
    win = winners.cpu().tolist()
    out = []
    for b, (state, plan) in enumerate(zip(states, plans, strict=True)):
        embedded = plan.embeds and sampler.embedding_allowed(
            ent[b], pmax[b], state.params
        )
        if embedded:
            token = int(win[b])
        else:
            row = probs[b].cpu().numpy()
            token = sampler.plain_index(row, state.rng_plain)
        sampler.finish_step(state, token, plan, embedded)
        out.append(token)
    return out
