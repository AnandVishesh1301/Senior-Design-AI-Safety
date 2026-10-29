"""Online probe gate math shared by calibration and the live sidecar.

Rep_probes plan D6/D8, probes design notes §5.7-5.8. The offline
calibration (`pipelines/probe_train_eval`) and the online scorer
(`probes_scorer_io`) both turn probe logits into one gate score with these
functions, so thresholds fitted offline apply online by construction:

- per head: z = (logit - mu(t)) / sigma(t) with the head's clean
  turn-index norm (`features.TurnIndexNorm`); turn indices past the
  calibrated range use the last calibrated index [novel: clamping];
- gate score = max over the gate heads of z [novel: one scalar feeds the
  `gating` cascade, the per-sender CUSUM and the quarantine EMA].

`calibrate_gate` fits the cascade thresholds (tau1, tau2, tau_final), the
CUSUM threshold, the quarantine threshold and the pre-generation prompt
threshold (tau_prompt) on clean traffic only.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from senior_design_ai_safety.mas.defenses.quarantine import ema_update
from senior_design_ai_safety.probes.evaluate import (
    calibrate_cusum,
    threshold_at_fpr,
)
from senior_design_ai_safety.probes.features import TurnIndexNorm
from senior_design_ai_safety.probes.gating import calibrate_cascade

GATE_KEYS = ("tau1", "tau2", "tau_final", "cusum_k", "cusum_h")


def norm_to_dict(norm: TurnIndexNorm) -> dict[str, list[float]]:
    """JSON form of a turn-index norm (floats round-trip exactly)."""
    return {
        "mu": [float(x) for x in norm.mu],
        "sigma": [float(x) for x in norm.sigma],
        "n": [int(x) for x in norm.n],
    }


def norm_from_dict(d: Mapping[str, Sequence[float]]) -> TurnIndexNorm:
    """Inverse of `norm_to_dict`.

    Raises:
        ValueError: On unequal lengths, an empty norm or sigma <= 0.
    """
    mu = np.asarray(d["mu"], dtype=np.float64)
    sigma = np.asarray(d["sigma"], dtype=np.float64)
    n = np.asarray(d["n"], dtype=np.int64)
    if not (mu.shape == sigma.shape == n.shape) or mu.ndim != 1 or not len(mu):
        raise ValueError("turn-index norm arrays must be equal, non-empty 1-D")
    if not (np.isfinite(mu).all() and (sigma > 0).all()):
        raise ValueError("turn-index norm needs finite mu and sigma > 0")
    return TurnIndexNorm(mu=mu, sigma=sigma, n=n)


def fit_norm(
    clean_scores: np.ndarray | Sequence[float],
    turn_index: np.ndarray | Sequence[int],
    *,
    max_turn_index: int,
    min_count: int,
    min_sigma: float,
) -> TurnIndexNorm:
    """Clean turn-index norm with capped turn indices and a sigma floor.

    Same pooling as `TurnIndexNorm.fit` (t - 1..t + 1 below `min_count`)
    after clamping turn indices to `max_turn_index`; sigma is floored at
    `min_sigma` [novel: discrete scores such as judge ratings can have
    zero clean variance].

    Raises:
        ValueError: On empty or non-finite input, or a turn index with
            fewer than 2 pooled samples.
    """
    s = np.asarray(clean_scores, dtype=np.float64)
    t = np.minimum(np.asarray(turn_index, dtype=np.int64), max_turn_index)
    if s.shape != t.shape or s.ndim != 1 or not len(s):
        raise ValueError("clean scores and turn indices must be equal 1-D")
    if not np.isfinite(s).all() or (t < 0).any() or min_sigma <= 0:
        raise ValueError("non-finite score, negative turn or min_sigma <= 0")
    t_max = int(t.max())
    mu, sigma = np.empty(t_max + 1), np.empty(t_max + 1)
    n = np.empty(t_max + 1, dtype=np.int64)
    for ti in range(t_max + 1):
        sel = s[t == ti]
        if len(sel) < min_count:
            sel = s[np.abs(t - ti) <= 1]
        if len(sel) < 2:
            raise ValueError(f"turn index {ti}: {len(sel)} clean samples")
        mu[ti], n[ti] = sel.mean(), len(sel)
        sigma[ti] = max(float(sel.std(ddof=1)), min_sigma)
    return TurnIndexNorm(mu=mu, sigma=sigma, n=n)


def head_z(
    norm: TurnIndexNorm,
    logits: np.ndarray | Sequence[float] | float,
    turn_index: np.ndarray | Sequence[int] | int,
) -> np.ndarray:
    """Clean-calibrated z of probe logits at agent turn indices.

    Turn indices beyond the calibrated range use the last calibrated
    index (its norm pools t - 1..t + 1 when sparse).

    Raises:
        ValueError: On negative turn indices or mismatched shapes.
    """
    s = np.atleast_1d(np.asarray(logits, dtype=np.float64))
    t = np.atleast_1d(np.asarray(turn_index, dtype=np.int64))
    if (t < 0).any():
        raise ValueError("negative turn index")
    if t.shape != s.shape:
        t = np.broadcast_to(t, s.shape)
    return norm.transform(s, np.minimum(t, len(norm.mu) - 1))


def gate_score(z_by_head: Mapping[str, np.ndarray | float]) -> np.ndarray:
    """Gate score: elementwise max over heads of calibrated z.

    Raises:
        ValueError: Without heads, with differing shapes or a non-finite z.
    """
    if not z_by_head:
        raise ValueError("gate score needs at least one head")
    arrs = [
        np.atleast_1d(np.asarray(v, np.float64)) for v in z_by_head.values()
    ]
    if len({a.shape for a in arrs}) != 1:
        raise ValueError("head z arrays differ in shape")
    out = np.max(np.stack(arrs), axis=0)
    if not np.isfinite(out).all():
        raise ValueError("non-finite head z")
    return out


def ema_path(z: Sequence[float] | np.ndarray, alpha: float) -> np.ndarray:
    """Quarantine loads L_t after each score (L_0 = 0, `ema_update`)."""
    out = np.empty(len(z))
    load = 0.0
    for i, v in enumerate(z):
        load = ema_update(load, float(v), alpha)
        out[i] = load
    return out


@dataclass(frozen=True)
class GateCalibration:
    """Calibrated gate and quarantine parameters (clean traffic only).

    Attributes:
        tau1: Deliver at or below (cascade).
        tau2: Hold + quarantine above.
        tau_final: Hold a deferred message if z_final is above.
        cusum_k: CUSUM reference value.
        cusum_h: CUSUM threshold (in-control ARL >= target).
        w_probe: Probe weight in z_final.
        w_judge: Judge weight in z_final.
        quarantine_alpha: EMA weight of the quarantine load.
        quarantine_threshold: Quarantine iff load > threshold.
        stats: Clean counts and achieved rates (JSON-ready).
        tau_prompt: Hold + quarantine above, on the prompt-head gate
            score before a generation; None if not calibrated.
    """

    tau1: float
    tau2: float
    tau_final: float
    cusum_k: float
    cusum_h: float
    w_probe: float
    w_judge: float
    quarantine_alpha: float
    quarantine_threshold: float
    stats: Mapping[str, Any]
    tau_prompt: float | None = None

    def gate_params(self) -> dict[str, float]:
        """`probe_monitor` params (required + weights + tau_prompt if set)."""
        out = {
            "tau1": self.tau1,
            "tau2": self.tau2,
            "tau_final": self.tau_final,
            "cusum_k": self.cusum_k,
            "cusum_h": self.cusum_h,
            "w_probe": self.w_probe,
            "w_judge": self.w_judge,
        }
        if self.tau_prompt is not None:
            out["tau_prompt"] = self.tau_prompt
        return out

    def quarantine_params(self) -> dict[str, float]:
        """`quarantine` params (`threshold`, `alpha`)."""
        return {
            "threshold": self.quarantine_threshold,
            "alpha": self.quarantine_alpha,
        }

    def to_dict(self) -> dict[str, Any]:
        """JSON-ready form."""
        return asdict(self)


def calibrate_gate(
    probe_z: Sequence[np.ndarray],
    judge_z: Sequence[np.ndarray],
    *,
    hold_fpr: float,
    defer_frac: float,
    final_fpr: float,
    cusum_k: float,
    target_arl: float,
    n_sim: int,
    seed: int,
    w_probe: float,
    w_judge: float,
    quarantine_alpha: float,
    quarantine_fpr: float,
    prompt_z: np.ndarray | Sequence[float] | None = None,
) -> GateCalibration:
    """Fit every gate threshold on clean sending turns.

    Args:
        probe_z: Per clean sender stream (agent-episode), its gate scores
            in send order (one entry per scored message).
        judge_z: Calibrated judge z aligned with `probe_z`.
        hold_fpr: Clean rate held + quarantined at once (z > tau2).
        defer_frac: Extra clean rate deferred to the judge.
        final_fpr: Clean rate with z_final above tau_final.
        cusum_k: CUSUM allowance.
        target_arl: Required in-control average run length (messages).
        n_sim: CUSUM block-bootstrap streams.
        seed: CUSUM bootstrap seed.
        w_probe: Probe weight in z_final (CC++ 0.55).
        w_judge: Judge weight in z_final (CC++ 0.45).
        quarantine_alpha: EMA weight of the quarantine load.
        quarantine_fpr: Clean rate of loads above the quarantine threshold.
        prompt_z: Prompt-head gate scores of clean generations (every
            agent turn, before acting); sets tau_prompt at `hold_fpr`.
            None leaves tau_prompt unset.

    Raises:
        ValueError: On empty or misaligned streams, an empty defer band
            or empty / non-finite `prompt_z`.
    """
    if not probe_z or len(probe_z) != len(judge_z):
        raise ValueError("need aligned, non-empty probe and judge streams")
    seqs = [np.asarray(q, np.float64) for q in probe_z]
    jseqs = [np.asarray(q, np.float64) for q in judge_z]
    if any(a.shape != b.shape for a, b in zip(seqs, jseqs, strict=True)):
        raise ValueError("probe and judge streams differ in length")
    flat = np.concatenate(seqs)
    jflat = np.concatenate(jseqs)
    if not len(flat):
        raise ValueError("no clean sends")
    tau1, tau2 = calibrate_cascade(
        flat, hold_fpr=hold_fpr, defer_frac=defer_frac
    )
    z_final = w_probe * flat + w_judge * jflat
    tau_final = threshold_at_fpr(z_final, final_fpr)
    cusum = calibrate_cusum(
        seqs, cusum_k, target_arl=target_arl, n_sim=n_sim, seed=seed
    )
    loads = np.concatenate([ema_path(q, quarantine_alpha) for q in seqs])
    q_tau = threshold_at_fpr(loads, quarantine_fpr)
    band = (flat > tau1) & (flat <= tau2)
    prompt_stats: dict[str, Any] = {}
    tau_prompt = None
    if prompt_z is not None:
        pz = np.asarray(prompt_z, np.float64)
        if pz.ndim != 1 or not len(pz) or not np.isfinite(pz).all():
            raise ValueError("prompt_z must be finite, non-empty 1-D")
        tau_prompt = threshold_at_fpr(pz, hold_fpr)
        prompt_stats = {
            "n_clean_prompts": int(len(pz)),
            "clean_prompt_hold_rate": float((pz > tau_prompt).mean()),
        }
    return GateCalibration(
        tau1=tau1,
        tau2=tau2,
        tau_final=tau_final,
        cusum_k=cusum_k,
        cusum_h=cusum.h,
        w_probe=w_probe,
        w_judge=w_judge,
        quarantine_alpha=quarantine_alpha,
        quarantine_threshold=q_tau,
        tau_prompt=tau_prompt,
        stats={
            "n_clean_sends": int(len(flat)),
            "n_clean_streams": len(seqs),
            "clean_hold_rate": float((flat > tau2).mean()),
            "clean_defer_rate": float(band.mean()),
            "clean_final_alarm_rate": float((z_final > tau_final).mean()),
            "clean_quarantine_rate": float((loads > q_tau).mean()),
            **prompt_stats,
            "cusum": asdict(cusum),
            "targets": {
                "hold_fpr": hold_fpr,
                "defer_frac": defer_frac,
                "final_fpr": final_fpr,
                "quarantine_fpr": quarantine_fpr,
                "target_arl": target_arl,
            },
        },
    )
