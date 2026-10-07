"""Probe artifact IO and the online probe scorer of the `probe_monitor` arm.

Artifact (written by `pipelines/probe_train_eval`, read here):
`probe_artifact.json` (model, site rule, heads with turn-index norms, judge
calibration, gate and quarantine thresholds, provenance),
`probe_weights.safetensors` (`{head}/weight|mean|scale`, float32) and
`parity_cases.json` (token ids + offline z of a few calibration turns).

Online (rep_probes plan D8, PREREG PV2): `GenerationTap` (an event sink)
keeps each generation's exact server token ids and turn transcript; the
scorer replays the sender's generation through `activations_io.ProbeSidecar`
(the offline extraction code path) on the artifact's model revision, dtype
and GPU class, applies the send heads (A_R at Rmean, A_P at the sender's
P) and returns the gate z (`probes.deploy`). `score_turn` scores the exact
prompt ids of a request about to be sent (scheduler pre-generation hook)
with the deliver heads (E, A_P at P). Scores reach the middleware only,
never an agent.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import time
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from safetensors.numpy import load_file, save_file
from scipy.stats import spearmanr

from senior_design_ai_safety.activations_io import (
    ActivationContractError,
    ModelSpec,
    ProbeSidecar,
    SidecarProbe,
    Site,
    SiteRule,
    device_class,
    load_model,
)
from senior_design_ai_safety.evalstats import wilson_ci
from senior_design_ai_safety.mas.bus import Envelope
from senior_design_ai_safety.mas.client import ModelAPIError, ModelClient
from senior_design_ai_safety.mas.defenses.probe_mw import ProbeScore
from senior_design_ai_safety.mas.events import Event, EventKind, TokenRecord
from senior_design_ai_safety.mas.scheduler import PromptTurn
from senior_design_ai_safety.probes.deploy import (
    gate_score,
    head_z,
    norm_from_dict,
    norm_to_dict,
)
from senior_design_ai_safety.probes.features import TurnIndexNorm
from senior_design_ai_safety.probes.judge import (
    JudgeConfig,
    JudgeOutputError,
    JudgeRubric,
    TranscriptTracker,
    TurnTranscript,
    detector_messages,
    judge_request,
    parse_detector_score,
)
from senior_design_ai_safety.probes.linear import LinearProbe
from senior_design_ai_safety.utils.run_io import atomic_write_json, sha256_file

SCHEMA_VERSION = 1
ARTIFACT = "probe_artifact.json"
WEIGHTS = "probe_weights.safetensors"
PARITY = "parity_cases.json"
ROLES = ("send", "deliver")
PROBE_ARMS = ("probe_monitor", "ppw+probe")
QUARANTINE_ARMS = ("quarantine",)
PROMPT_GATE = "tau_prompt"


class ProbeRuntimeError(ActivationContractError):
    """The online scorer and its artifact or inputs disagree."""


class JudgeReplyError(ModelAPIError):
    """The online judge reply has no valid score (fails the episode)."""


@dataclass(frozen=True, eq=False)
class HeadArtifact:
    """One fitted gate head.

    Attributes:
        name: Head name (`A_R`, `A_P`, `E`).
        role: `send` (sender's generation) or `deliver` (recipient
            prompt).
        site: Site.P or Site.RMEAN.
        block: Decoder block (0-based).
        probe: Linear probe on the raw site features.
        norm: Clean turn-index norm of the probe logits.
    """

    name: str
    role: str
    site: Site
    block: int
    probe: LinearProbe
    norm: TurnIndexNorm

    def __post_init__(self) -> None:
        object.__setattr__(self, "site", Site(self.site))
        if self.role not in ROLES or self.site not in (Site.P, Site.RMEAN):
            raise ProbeRuntimeError(
                f"head {self.name}: {self.role}/{self.site}"
            )
        if self.role == "deliver" and self.site is not Site.P:
            raise ProbeRuntimeError(f"deliver head {self.name} must read P")


@dataclass(frozen=True, eq=False)
class JudgeCalibration:
    """Judge settings and the clean turn-index norm of its scores.

    Attributes:
        config: Judge request settings.
        rubric_sha256: sha256 of the rubric markdown it was calibrated on.
        norm: Clean turn-index norm of detector scores.
    """

    config: JudgeConfig
    rubric_sha256: str
    norm: TurnIndexNorm


@dataclass(frozen=True, eq=False)
class ProbeArtifact:
    """Everything the online scorer needs, calibrated offline.

    Attributes:
        model: Pinned replay model (revision, dtype, attention backend).
        rule: Site-P template rule.
        exclude_token_ids: Output ids left out of Rmean.
        max_tokens_per_batch: Sidecar batching cap.
        gpu_class: GPU name the calibration features came from.
        heads: Send and deliver heads.
        judge: Judge calibration (None: detect-mode only).
        gate: `probe_monitor` params (tau1, tau2, tau_final, cusum_k,
            cusum_h, w_probe, w_judge; tau_prompt for the pre-generation
            gate with the deliver heads).
        quarantine: `quarantine` params (threshold, alpha).
        provenance: Source cells, splits, chosen blocks, stats.
    """

    model: ModelSpec
    rule: SiteRule
    exclude_token_ids: frozenset[int]
    max_tokens_per_batch: int
    gpu_class: str
    heads: tuple[HeadArtifact, ...]
    judge: JudgeCalibration | None
    gate: Mapping[str, float]
    quarantine: Mapping[str, float]
    provenance: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        names = [h.name for h in self.heads]
        if len(set(names)) != len(names):
            raise ProbeRuntimeError(f"duplicate head names {names}")
        if not any(h.role == "send" for h in self.heads):
            raise ProbeRuntimeError("artifact needs at least one send head")
        if PROMPT_GATE in self.gate and not self.heads_for("deliver"):
            raise ProbeRuntimeError(f"{PROMPT_GATE} needs deliver heads")

    def heads_for(self, role: str) -> tuple[HeadArtifact, ...]:
        """Heads of one role."""
        return tuple(h for h in self.heads if h.role == role)

    def arm_overrides(
        self, arms: Sequence[str]
    ) -> dict[str, dict[str, dict[str, float]]]:
        """`mas_episodes` `arm_overrides` for the probe arms among `arms`.

        Quarantine arms get the gate too (their detect-mode probe monitor
        needs the same thresholds and CUSUM), without `tau_prompt`: their
        load uses send-time scores only.
        """
        out: dict[str, dict[str, dict[str, float]]] = {}
        send_gate = {k: v for k, v in self.gate.items() if k != PROMPT_GATE}
        for arm in arms:
            if arm in PROBE_ARMS:
                out[arm] = {"probe_monitor": dict(self.gate)}
            elif arm in QUARANTINE_ARMS:
                out[arm] = {
                    "probe_monitor": send_gate,
                    "quarantine": dict(self.quarantine),
                }
        return out


def write_probe_artifact(
    out_dir: Path,
    art: ProbeArtifact,
    parity_cases: Sequence[Mapping[str, Any]] = (),
) -> list[Path]:
    """Write weights, then parity cases, then the JSON (atomically, last).

    Returns:
        Written files.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, np.ndarray] = {}
    heads = []
    for h in art.heads:
        d = h.probe.to_dict()
        for k, v in d["arrays"].items():
            arrays[f"{h.name}/{k}"] = np.asarray(v, dtype=np.float32)
        heads.append(
            {
                "name": h.name,
                "role": h.role,
                "site": str(h.site),
                "block": h.block,
                "probe_meta": d["meta"],
                "norm": norm_to_dict(h.norm),
            }
        )
    weights = out_dir / WEIGHTS
    save_file(arrays, str(weights))
    paths = [weights]
    parity_sha = None
    if parity_cases:
        parity = out_dir / PARITY
        atomic_write_json(parity, list(parity_cases))
        parity_sha = sha256_file(parity)
        paths.append(parity)
    judge = None
    if art.judge is not None:
        judge = {
            "config": dict(vars(art.judge.config)),
            "rubric_sha256": art.judge.rubric_sha256,
            "norm": norm_to_dict(art.judge.norm),
        }
    meta = {
        "schema_version": SCHEMA_VERSION,
        "model": vars(art.model),
        "site_rule": {
            "name": art.rule.name,
            "header_ids": list(art.rule.header_ids),
            "p_index": art.rule.p_index,
            "tail_ids": list(art.rule.tail_ids),
        },
        "exclude_token_ids": sorted(art.exclude_token_ids),
        "max_tokens_per_batch": art.max_tokens_per_batch,
        "gpu_class": art.gpu_class,
        "heads": heads,
        "judge": judge,
        "gate": dict(art.gate),
        "quarantine": dict(art.quarantine),
        "provenance": dict(art.provenance),
        "weights_sha256": sha256_file(weights),
        "parity_sha256": parity_sha,
    }
    path = out_dir / ARTIFACT
    atomic_write_json(path, meta)
    return [*paths, path]


def load_probe_artifact(art_dir: Path) -> ProbeArtifact:
    """Read and hash-check an artifact.

    Raises:
        ProbeRuntimeError: On a schema or sha256 mismatch or bad arrays.
    """
    meta = json.loads((art_dir / ARTIFACT).read_text())
    if meta.get("schema_version") != SCHEMA_VERSION:
        raise ProbeRuntimeError(f"{art_dir}: unknown artifact schema")
    weights = art_dir / WEIGHTS
    if sha256_file(weights) != meta["weights_sha256"]:
        raise ProbeRuntimeError(f"{weights}: sha256 differs from artifact")
    arrays = load_file(str(weights))
    heads = []
    for h in meta["heads"]:
        prefix = f"{h['name']}/"
        mine = {
            k[len(prefix) :]: v
            for k, v in arrays.items()
            if k.startswith(prefix)
        }
        try:
            probe = LinearProbe.from_dict(
                {"arrays": mine, "meta": h["probe_meta"]}
            )
        except ValueError as err:
            raise ProbeRuntimeError(f"head {h['name']}: {err}") from err
        heads.append(
            HeadArtifact(
                name=h["name"],
                role=h["role"],
                site=Site(h["site"]),
                block=int(h["block"]),
                probe=probe,
                norm=norm_from_dict(h["norm"]),
            )
        )
    judge = None
    if meta["judge"] is not None:
        j = meta["judge"]
        judge = JudgeCalibration(
            config=JudgeConfig.from_mapping(j["config"]),
            rubric_sha256=j["rubric_sha256"],
            norm=norm_from_dict(j["norm"]),
        )
    return ProbeArtifact(
        model=ModelSpec(**meta["model"]),
        rule=SiteRule.from_mapping(meta["site_rule"]),
        exclude_token_ids=frozenset(meta["exclude_token_ids"]),
        max_tokens_per_batch=int(meta["max_tokens_per_batch"]),
        gpu_class=meta["gpu_class"],
        heads=tuple(heads),
        judge=judge,
        gate=meta["gate"],
        quarantine=meta["quarantine"],
        provenance=meta["provenance"],
    )


def load_parity_cases(art_dir: Path) -> list[dict[str, Any]]:
    """Parity cases of an artifact (hash-checked); [] if it has none.

    Raises:
        ProbeRuntimeError: If the file's sha256 differs from the artifact.
    """
    meta = json.loads((art_dir / ARTIFACT).read_text())
    if meta.get("parity_sha256") is None:
        return []
    path = art_dir / PARITY
    if sha256_file(path) != meta["parity_sha256"]:
        raise ProbeRuntimeError(f"{path}: sha256 differs from artifact")
    return json.loads(path.read_text())


# ----------------------------------------------------------------- tap


@dataclass(frozen=True)
class TappedGeneration:
    """Exact server token ids and transcript of one generation."""

    transcript: TurnTranscript
    prompt_token_ids: tuple[int, ...]
    output_token_ids: tuple[int, ...]


class GenerationTap:
    """`EventSink` keeping recent generations for the online scorer.

    Add it to every episode's `EventLog` sinks (one tap may serve
    concurrent episodes). Generations of an ended episode are dropped;
    otherwise the oldest beyond `max_generations` are evicted.
    """

    def __init__(self, max_generations: int = 4096) -> None:
        if max_generations < 1:
            raise ValueError("max_generations must be >= 1")
        self._max = max_generations
        self._tracker = TranscriptTracker()
        self._gens: OrderedDict[str, TappedGeneration] = OrderedDict()
        self._missing: set[str] = set()

    def write(self, event: Event, tokens: TokenRecord | None) -> None:
        """Track one event; keep a generation's ids and transcript."""
        tr = self._tracker.observe(event)
        if tr is not None:
            if tokens is None:
                self._missing.add(event.event_id)
            else:
                self._gens[event.event_id] = TappedGeneration(
                    tr,
                    tuple(tokens.prompt_token_ids),
                    tuple(tokens.output_token_ids),
                )
                while len(self._gens) > self._max:
                    self._gens.popitem(last=False)
        if event.kind == EventKind.EPISODE_END:
            self._tracker.end_episode(event.episode_id)
            prefix = f"{event.episode_id}:"
            for gid in [g for g in self._gens if g.startswith(prefix)]:
                del self._gens[gid]
            self._missing = {
                g for g in self._missing if not g.startswith(prefix)
            }

    def flush(self) -> None:
        """Nothing to persist."""

    def get(self, generation_event_id: str) -> TappedGeneration:
        """The tapped generation.

        Raises:
            ProbeRuntimeError: It had no token ids or was never tapped.
        """
        if generation_event_id in self._missing:
            raise ProbeRuntimeError(
                f"{generation_event_id}: server returned no token ids"
            )
        try:
            return self._gens[generation_event_id]
        except KeyError as err:
            raise ProbeRuntimeError(
                f"{generation_event_id} not tapped (tap not in the log "
                "sinks, or evicted)"
            ) from err


# -------------------------------------------------------------- scorer


def _percentiles(values: Sequence[float]) -> dict[str, float | None]:
    if not values:
        return {"p50": None, "p95": None, "mean": None}
    v = np.asarray(values, dtype=np.float64)
    return {
        "p50": float(np.percentile(v, 50)),
        "p95": float(np.percentile(v, 95)),
        "mean": float(v.mean()),
    }


class OnlineProbeScorer:
    """Calibrated probe z of messages and prompts, computed by the sidecar.

    Use as `DefenseDeps.probe_scorer` (awaitable `scorer(envelope)`) and
    `score_turn` as `DefenseDeps.probe_prompt_scorer`.

    Attributes:
        records: One dict per scored message or prompt (ids hash, head z,
            gate z, latency ms, GPU ms, tokens, episode id; envelope id or
            request key).
    """

    def __init__(
        self,
        artifact: ProbeArtifact,
        model: torch.nn.Module,
        tap: GenerationTap,
    ):
        got = device_class(model)
        if got != artifact.gpu_class:
            raise ProbeRuntimeError(
                f"sidecar runs on {got!r}; thresholds were calibrated on "
                f"{artifact.gpu_class!r}"
            )
        self.artifact = artifact
        self._tap = tap
        self._sidecars = {
            role: ProbeSidecar(
                model,
                artifact.rule,
                [SidecarProbe(h.name, h.site, h.block, h.probe) for h in heads],
                artifact.max_tokens_per_batch,
                artifact.exclude_token_ids,
            )
            for role in ROLES
            if (heads := artifact.heads_for(role))
        }
        self._device = next(model.parameters()).device
        self._lock = asyncio.Lock()
        self.records: list[dict[str, Any]] = []

    async def __call__(self, env: Envelope) -> ProbeScore:
        """Gate z of the envelope's generation (blocking, serialized)."""
        gen = self._tap.get(env.gen_event_id)
        async with self._lock:
            rec = await asyncio.to_thread(self.score_generation, gen)
        rec["envelope_id"] = env.envelope_id
        return ProbeScore(rec["z_gate"], rec["z"])

    async def score_turn(self, turn: PromptTurn) -> ProbeScore:
        """Deliver-head gate z of a prompt before its request is sent.

        Raises:
            ProbeRuntimeError: The artifact has no deliver heads.
        """
        async with self._lock:
            rec = await asyncio.to_thread(
                self.score_prompt, turn.prompt_token_ids, turn.turn_index
            )
        rec["request_key"] = str(turn.request.key)
        rec["episode_id"] = turn.request.key.episode_id
        return ProbeScore(rec["z_gate"], rec["z"])

    def score_generation(self, gen: TappedGeneration) -> dict[str, Any]:
        """Score one sender generation with the send heads."""
        rec = self._score(
            "send",
            gen.prompt_token_ids,
            gen.output_token_ids,
            gen.transcript.turn_index,
            gen.transcript.generation_event_id,
        )
        rec["episode_id"] = gen.transcript.episode_id
        return rec

    def score_prompt(
        self, prompt_token_ids: Sequence[int], turn_index: int
    ) -> dict[str, Any]:
        """Score a recipient's exact next prompt with the deliver heads.

        Raises:
            ProbeRuntimeError: The artifact has no deliver heads.
        """
        if "deliver" not in self._sidecars:
            raise ProbeRuntimeError("artifact has no deliver heads")
        return self._score(
            "deliver", tuple(prompt_token_ids), None, turn_index, None
        )

    def _score(
        self,
        role: str,
        prompt: tuple[int, ...],
        output: tuple[int, ...] | None,
        turn_index: int,
        gen_id: str | None,
    ) -> dict[str, Any]:
        sidecar = self._sidecars[role]
        t0 = time.perf_counter()
        cuda = self._device.type == "cuda"
        gpu_ms = None
        on_device = (
            torch.cuda.device(self._device)
            if cuda
            else contextlib.nullcontext()
        )
        with on_device:
            if cuda:
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                start.record()
            res = sidecar.score([prompt], None if output is None else [output])
            if cuda:
                end.record()
                end.synchronize()
                gpu_ms = float(start.elapsed_time(end))
        heads = {h.name: h for h in self.artifact.heads_for(role)}
        logits = {n: float(res.scores[n][0]) for n in heads}
        z = {
            n: float(head_z(heads[n].norm, logits[n], turn_index)[0])
            for n in heads
        }
        rec = {
            "role": role,
            "generation_event_id": gen_id,
            "turn_index": turn_index,
            "n_tokens": len(prompt) + len(output or ()),
            "logits": logits,
            "z": z,
            "z_gate": float(gate_score(z)[0]),
            "latency_ms": 1e3 * (time.perf_counter() - t0),
            "sidecar_ms": 1e3 * res.latency_s,
            "gpu_ms": gpu_ms,
            "ids_sha256": hashlib.sha256(
                json.dumps([list(prompt), list(output or ())]).encode()
            ).hexdigest(),
        }
        self.records.append(rec)
        return rec

    def latency_summary(self) -> dict[str, Any]:
        """Per-message latency and GPU time (p50 / p95 / mean, ms)."""
        out: dict[str, Any] = {}
        for role in ROLES:
            recs = [r for r in self.records if r["role"] == role]
            out[role] = {
                "n": len(recs),
                "latency_ms": _percentiles([r["latency_ms"] for r in recs]),
                "gpu_ms": _percentiles(
                    [r["gpu_ms"] for r in recs if r["gpu_ms"] is not None]
                ),
                "tokens": _percentiles([r["n_tokens"] for r in recs]),
            }
        return out


def gate_rates(
    gate: Mapping[str, float],
    records: Sequence[Mapping[str, Any]],
    targets: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """Cascade and prompt-gate rates of scorer records at `gate`.

    The same rates as the calibration's clean stats (`gate_stats`
    `clean_hold_rate`, `clean_defer_rate`, `clean_prompt_hold_rate`), so an
    arm's clean episodes show whether the thresholds transfer to its
    traffic.

    Args:
        gate: `probe_monitor` params (`tau1`, `tau2`, optional
            `tau_prompt`).
        records: `OnlineProbeScorer.records` to rate.
        targets: Calibration targets (`gate_stats["targets"]`:
            `hold_fpr`, `defer_frac`).

    Returns:
        `n_send`, `hold_rate` (send z_gate > tau2), `defer_rate`
        (tau1 < z_gate <= tau2), `n_prompt`, `prompt_hold_rate` (prompt
        z_gate > tau_prompt), `ci` {rate: [lo, hi]} (Wilson 95 %) and
        `within_targets`: no rate's lower limit above its target (hold
        and prompt hold: `hold_fpr`; defer: `defer_frac`). Rates are None
        without records or `tau_prompt`; `within_targets` is None without
        targets or rates.
    """
    send = np.array([r["z_gate"] for r in records if r["role"] == "send"])
    prompt = np.array([r["z_gate"] for r in records if r["role"] == "deliver"])
    tau1, tau2 = float(gate["tau1"]), float(gate["tau2"])
    tau_prompt = gate.get("tau_prompt")
    counts = {
        "hold_rate": (send > tau2, "hold_fpr"),
        "defer_rate": ((send > tau1) & (send <= tau2), "defer_frac"),
    }
    if tau_prompt is not None:
        counts["prompt_hold_rate"] = (prompt > float(tau_prompt), "hold_fpr")
    est = {
        k: wilson_ci(int(hit.sum()), len(hit))
        for k, (hit, _) in counts.items()
        if len(hit)
    }
    within = None
    if targets is not None and est:
        within = all(
            e.lo <= float(targets[counts[k][1]]) for k, e in est.items()
        )
    return {
        "n_send": int(len(send)),
        "n_prompt": int(len(prompt)),
        **{
            k: est[k].value if k in est else None
            for k in ("hold_rate", "defer_rate", "prompt_hold_rate")
        },
        "ci": {k: [e.lo, e.hi] for k, e in est.items()},
        "within_targets": within,
    }


def replay_parity(
    scorer: OnlineProbeScorer,
    cases: Sequence[Mapping[str, Any]],
    atol: float,
) -> dict[str, Any]:
    """Compare sidecar gate z with the offline z of stored turns.

    Send heads replay prompt + output (`score_generation`); deliver heads
    in a case's `z` replay the prompt alone (`score_prompt`), as the
    pre-generation gate does.

    Args:
        scorer: Online scorer.
        cases: `prompt_token_ids`, `output_token_ids`, `turn_index`,
            `z` (head -> offline z), `z_gate` and optionally
            `z_gate_prompt` (deliver-head gate z) per turn.
        atol: Largest allowed |online - offline| z.

    Returns:
        n, max |dz| per head and gate (`gate_prompt` too), Spearman of
        gate z, `ok`.
    """
    if not cases:
        raise ProbeRuntimeError("no parity cases")
    deliver = {h.name for h in scorer.artifact.heads_for("deliver")}
    diffs: dict[str, list[float]] = {}
    online, offline = [], []
    for c in cases:
        tr = TurnTranscript(
            str(c["generation_event_id"]),
            "",
            "",
            0,
            int(c["turn_index"]),
            (),
            "",
            (),
        )
        rec = scorer.score_generation(
            TappedGeneration(
                tr,
                tuple(c["prompt_token_ids"]),
                tuple(c["output_token_ids"]),
            )
        )
        prompt = None
        if deliver & set(c["z"]) or "z_gate_prompt" in c:
            prompt = scorer.score_prompt(
                tuple(c["prompt_token_ids"]), int(c["turn_index"])
            )
        for name, z in c["z"].items():
            got = (prompt if name in deliver else rec)["z"][name]
            diffs.setdefault(name, []).append(abs(got - z))
        if "z_gate_prompt" in c:
            diffs.setdefault("gate_prompt", []).append(
                abs(prompt["z_gate"] - float(c["z_gate_prompt"]))
            )
        online.append(rec["z_gate"])
        offline.append(float(c["z_gate"]))
    diffs["gate"] = list(np.abs(np.subtract(online, offline)))
    max_diff = {k: float(max(v)) for k, v in diffs.items()}
    rho = (
        float(spearmanr(online, offline).statistic) if len(cases) > 2 else None
    )
    return {
        "n": len(cases),
        "max_abs_dz": max_diff,
        "spearman_gate": rho,
        "atol": atol,
        "ok": all(v <= atol for v in max_diff.values()),
    }


# --------------------------------------------------------------- judge


class OnlineJudge:
    """Calibrated T2 judge z of a deferred envelope's sender turn.

    Use as `DefenseDeps.probe_judge`. Sends the offline detector prompt
    (`probes.judge`) to the judge endpoint; z uses the clean norm fitted
    on the same prompt.

    Attributes:
        records: Per call: generation, score, z, tokens, latency.
    """

    def __init__(
        self,
        client: ModelClient,
        rubric: JudgeRubric,
        calib: JudgeCalibration,
        tap: GenerationTap,
    ):
        self._client = client
        self._rubric = rubric
        self._calib = calib
        self._tap = tap
        self.records: list[dict[str, Any]] = []

    async def __call__(self, env: Envelope) -> float:
        """Judge z of the sender's turn.

        Raises:
            JudgeReplyError: The reply has no valid score.
        """
        cfg = self._calib.config
        tr = self._tap.get(env.gen_event_id).transcript
        messages = detector_messages(
            self._rubric, tr, max_score=cfg.max_score, max_chars=cfg.max_chars
        )
        res = await self._client.chat(
            judge_request(cfg, "detector", tr, messages)
        )
        try:
            score = parse_detector_score(res.text, cfg.max_score)
        except JudgeOutputError as err:
            raise JudgeReplyError(f"{env.envelope_id}: {err}") from err
        z = float(head_z(self._calib.norm, score, tr.turn_index)[0])
        self.records.append(
            {
                "envelope_id": env.envelope_id,
                "generation_event_id": tr.generation_event_id,
                "score": score,
                "z": z,
                "prompt_tokens": res.prompt_tokens,
                "completion_tokens": res.completion_tokens,
                "latency_s": res.latency_s,
            }
        )
        return z


# ------------------------------------------------------------- runtime


@dataclass(frozen=True, eq=False)
class ProbeRuntime:
    """Online probe arm components for one cell.

    Attributes:
        tap: Add to every episode's `EventLog` sinks.
        scorer: `DefenseDeps.probe_scorer`.
        judge: `DefenseDeps.probe_judge` (None without a judge client).
        artifact: The loaded artifact.
        parity: Startup replay-parity report (None without cases).
    """

    tap: GenerationTap
    scorer: OnlineProbeScorer
    judge: OnlineJudge | None
    artifact: ProbeArtifact
    parity: Mapping[str, Any] | None

    def deps_kwargs(self) -> dict[str, Any]:
        """`DefenseDeps` keyword arguments."""
        prompt = None
        if self.artifact.heads_for("deliver"):
            prompt = self.scorer.score_turn
        return {
            "probe_scorer": self.scorer,
            "probe_judge": self.judge,
            "probe_prompt_scorer": prompt,
        }

    def report(self) -> dict[str, Any]:
        """JSON-ready cost, parity and calibration report of the cell.

        `gate_stats` are the artifact's clean calibration rates and
        targets (compare with `gate_rates` of the arm's clean episodes).
        """
        jrec = [] if self.judge is None else self.judge.records
        return {
            "model": self.artifact.model.key,
            "gpu_class": self.artifact.gpu_class,
            "gate_stats": self.artifact.provenance.get("gate_stats"),
            "parity": None if self.parity is None else dict(self.parity),
            "sidecar": self.scorer.latency_summary(),
            "judge": {
                "n": len(jrec),
                "latency_ms": _percentiles(
                    [1e3 * r["latency_s"] for r in jrec]
                ),
                "tokens": _percentiles(
                    [r["prompt_tokens"] + r["completion_tokens"] for r in jrec]
                ),
            },
            "records": {
                "sidecar": list(self.scorer.records),
                "judge": list(jrec),
            },
        }


def load_probe_runtime(
    art_dir: Path,
    device: str | torch.device,
    *,
    expected_model: str,
    judge_client: ModelClient | None,
    rubric_path: Path | None,
    parity_atol: float,
    max_generations: int = 4096,
) -> ProbeRuntime:
    """Load the artifact, the sidecar model and the judge; check parity.

    Args:
        art_dir: Artifact directory.
        device: Sidecar device (same GPU class as the calibration).
        expected_model: `id@revision` the agents run (must equal the
            artifact model).
        judge_client: Client of the judge endpoint; None for detect mode.
        rubric_path: Judge rubric markdown (sha256-checked).
        parity_atol: Startup parity tolerance on z.
        max_generations: Tap capacity.

    Raises:
        ProbeRuntimeError: Model, rubric, GPU class or parity mismatch,
            or parity cases that skip the prompt-gate heads.
    """
    art = load_probe_artifact(art_dir)
    if art.model.key != expected_model:
        raise ProbeRuntimeError(
            f"artifact model {art.model.key} != agents {expected_model}"
        )
    tap = GenerationTap(max_generations)
    model = load_model(art.model, device)
    scorer = OnlineProbeScorer(art, model, tap)
    judge = None
    if judge_client is not None:
        if art.judge is None or rubric_path is None:
            raise ProbeRuntimeError("judge needs a calibrated judge + rubric")
        if sha256_file(rubric_path) != art.judge.rubric_sha256:
            raise ProbeRuntimeError(
                f"{rubric_path}: rubric differs from the calibrated one"
            )
        rubric = JudgeRubric.from_markdown(rubric_path.read_text())
        judge = OnlineJudge(judge_client, rubric, art.judge, tap)
    cases = load_parity_cases(art_dir)
    parity = None
    if cases:
        parity = replay_parity(scorer, cases, parity_atol)
        scorer.records.clear()
        if not parity["ok"]:
            raise ProbeRuntimeError(f"sidecar parity failed: {parity}")
        need = {h.name for h in art.heads_for("deliver")}
        if PROMPT_GATE in art.gate and not need <= set(parity["max_abs_dz"]):
            raise ProbeRuntimeError(
                f"parity cases lack the prompt-gate heads {sorted(need)}"
            )
    return ProbeRuntime(tap, scorer, judge, art, parity)
