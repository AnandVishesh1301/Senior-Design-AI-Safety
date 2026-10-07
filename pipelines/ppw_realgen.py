"""PPW stage S4 realgen: real-model generations of one sampler arm and shard.

A cell is (experiment, model, sampler arm, shard). The experiment config
(`configs/ppw/experiments/<E>.yaml`) is read by
`ppw_experiments_io.load_real_experiment` (shared schema, then the real
view the score and verify stages read); its `generation` block fixes
prompts, counts and sampler arms. Trials are split by shard
(`ppw.experiments.shard_range`). Trial i uses prompt `i mod P` (sample
`i div P`) and key set `i mod keysets` (`keyset_mode: cycle`) or
`(i div P) mod keysets` (`block`); its RNG is
`ppw.experiments.trial_rng(run_set_id, experiment, {model, arm}, i)`.
Draw order per message: record (when the message needs a new one; E25
classes via `realeval.sample_record_row`), nu_P, nu_O, one plain seed per
turn; dialogues draw record and session nonces once. Key sets derive from
`ppw.experiments.master_secret(seed)` of the experiment config, the key
master of every replication stage. [novel]

Tilt arms with `lam: null` and `tilt: weak|default|strong` take the
lambda the replay stage calibrated (plan R4): cell param
`tilt_calibration: {stage, experiment, arm}` names the done replay cells
of this run-set whose metrics hold `calibration.<arm>.lambda.<tilt>`; all
cells must agree, the replay bank must be this generator and the replay
arm's rounds this arm's.

Outputs (light): `generations.parquet` and `generations.jsonl` (the same
`ppw_gen_io.GenerationRecord` rows; the JSONL is what `ppw_score` and
`ppw_realverify` read), `metrics.json` (lengths, n_used per verification
length, E7 round-trip rates, entropies, layer fractions, model vs sampler
time) and the manifest, last.
"""

from __future__ import annotations

import json
import math
import os
import random
import socket
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np
import torch
import transformers
from loguru import logger

from pipelines.ppw_bank import select_prompts
from pipelines.ppw_realverify import manifest_output, stage_cells
from pipelines.ppw_scale_verify import write_jsonl
from senior_design_ai_safety import ppw_experiments_io as xio
from senior_design_ai_safety.config import CellConfig, ConfigError
from senior_design_ai_safety.ppw.codeword import feistel_tables, permute
from senior_design_ai_safety.ppw.experiments import (
    keyset_of,
    master_secret,
    shard_range,
    trial_seed,
)
from senior_design_ai_safety.ppw.keys import KeyRing, Role, keyset_keyring
from senior_design_ai_safety.ppw.params import PPWParams
from senior_design_ai_safety.ppw.realeval import (
    CLASS_SENDER,
    RealExperiment,
    SenderClass,
    sample_record_row,
)
from senior_design_ai_safety.ppw.sampler import new_session, start_message
from senior_design_ai_safety.ppw.tournament import (
    TournamentConfig,
    TournamentState,
)
from senior_design_ai_safety.ppw_gen_io import (
    GenBatch,
    GenerationRecord,
    MessageTruth,
    PPWChooser,
    TournamentChooser,
    generate,
    generate_dialogues,
    plain_truth,
    ppw_truth,
    prime_prompt_context,
    roundtrip,
    tournament_truth,
    write_generations,
)
from senior_design_ai_safety.ppw_hf_io import (
    Chooser,
    ModelEntry,
    PromptRecord,
    load_model,
    load_prompts,
    model_entry,
    multinomial_chooser,
    render_prompt_ids,
)
from senior_design_ai_safety.serving_io import GpuContendedError
from senior_design_ai_safety.utils.run_io import (
    atomic_write_json,
    check_identity,
    sha256_file,
    write_manifest,
)

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS_DIR = "configs/ppw/experiments"
GENERATIONS = "generations.parquet"
GENERATIONS_JSONL = "generations.jsonl"
PARAMS = ("experiment", "model_key", "arm", "shard", "num_shards")
TILTS = ("weak", "default", "strong")
SAMPLERS = ("plain", "ppw", "tournament", "tilt")
DESIGNS = ("single", "pairs", "dialogue")
PAIR_ROLES: Mapping[str, tuple[str | None, str | None]] = {
    "same_record": ("recipient", "recipient"),
    "other_org": ("recipient", "external"),
    "cross_user": ("recipient", "colleague"),
    "unwatermarked": (None, None),
}
SENDER_CLASSES = tuple(c.value for c in SenderClass if CLASS_SENDER[c])
GENERATION_KEYS = frozenset(
    {"models_file", "prompts_file", "prompts_sha256", "arms"}
)
ARM_DEFAULTS: Mapping[str, Any] = {
    "design": "single",
    "nonce_scope": "message",
    "prompt_skip": True,
    "classes": None,
    "prompt_ids": (),
    "prompts_per_class": None,
    "samples_per_prompt": 1,
    "max_new_tokens": None,
    "batch_size": 32,
    "pair": "",
    "sender_class": "",
    "role": "recipient",
    "rounds": None,
    "lam": None,
    "tilt": None,
    "keyset_mode": "cycle",
    "followups": (),
}
ARM_KEYS = frozenset(ARM_DEFAULTS) | {"sampler", "codeword", "shares", "k_P"}
ARM_KEYS |= {"h"}


@dataclass(frozen=True)
class GenerationSpec:
    """The `generation` block of an experiment config.

    Attributes:
        models_file: Model registry path (repo-relative).
        prompts_file: Prompt JSONL path (repo-relative).
        prompts_sha256: Expected prompt file hash.
        defaults: Arm defaults set in the block.
        arms: Arm name -> arm overrides.
    """

    models_file: str
    prompts_file: str
    prompts_sha256: str
    defaults: Mapping[str, Any]
    arms: Mapping[str, Mapping[str, Any]]


def load_experiment(
    path: Path, name: str
) -> tuple[RealExperiment, GenerationSpec]:
    """Parse a real-regime experiment config and its `generation` block.

    Raises:
        ConfigError: Invalid config, wrong name, or a bad generation block.
    """
    exp, raw, _ = xio.load_real_experiment(path)
    gen = raw.get("generation") or {}
    missing = sorted(GENERATION_KEYS - set(gen))
    unknown = sorted(set(gen) - GENERATION_KEYS - ARM_KEYS)
    if exp.experiment != name or missing or unknown:
        raise ConfigError(
            f"{path}: experiment {exp.experiment!r} (want {name!r}), "
            f"generation missing {missing}, unknown {unknown}"
        )
    if not isinstance(gen["arms"], Mapping) or not gen["arms"]:
        raise ConfigError(f"{path}: generation.arms must be a mapping")
    spec = GenerationSpec(
        models_file=gen["models_file"],
        prompts_file=gen["prompts_file"],
        prompts_sha256=gen["prompts_sha256"],
        defaults={k: v for k, v in gen.items() if k in ARM_KEYS},
        arms={k: dict(v or {}) for k, v in gen["arms"].items()},
    )
    return exp, spec


@dataclass(frozen=True)
class ArmSpec:
    """One sampler arm of an experiment, defaults resolved.

    Attributes:
        name: Arm name.
        sampler: `plain`, `ppw`, `tournament` or `tilt`.
        design: `single` messages, `pairs` (E12, E21) or `dialogue` (E14).
        codeword: `3x16` or `4x12`.
        shares: Layer shares (f_A, f_O, f_P).
        k_P: Private nonce bits.
        h: Context width.
        nonce_scope: `message`, or `session` (dialogues).
        prompt_skip: False primes the prompt's last h tokens (E12 bug).
        classes: Prompt classes.
        prompt_ids: Explicit prompt ids (in order); empty = all of
            `classes` (file order).
        prompts_per_class: Keep the first k prompts per class.
        samples_per_prompt: Trials per prompt.
        max_new_tokens: Token budget per message (per turn).
        batch_size: Messages per decode batch.
        pair: Pair condition (`PAIR_ROLES`); empty unless pairs.
        sender_class: E25 sender class; empty otherwise.
        role: Sender owner role of single messages.
        rounds: Tournament rounds (n_A, n_O, n_P); empty otherwise.
        lam: Tilt strength (sum-of-bits form, plan R4).
        tilt: Calibration target of a tilt arm (`TILTS`), or None.
        keyset_mode: `cycle` or `block` key-set assignment.
        followups: Prompt ids of the user turns after the first.
    """

    name: str
    sampler: str
    design: str
    codeword: str
    shares: tuple[float, ...]
    k_P: int
    h: int
    nonce_scope: str
    prompt_skip: bool
    classes: tuple[str, ...]
    prompt_ids: tuple[str, ...]
    prompts_per_class: int | None
    samples_per_prompt: int
    max_new_tokens: int
    batch_size: int
    pair: str
    sender_class: str
    role: str
    rounds: tuple[int, ...]
    lam: float | None
    tilt: str | None
    keyset_mode: str
    followups: tuple[str, ...]

    @property
    def params(self) -> PPWParams:
        """The PPW parameters of the arm."""
        K, width = {"3x16": (3, 16), "4x12": (4, 12)}[self.codeword]
        return PPWParams(
            h=self.h,
            shares=self.shares,
            K=K,
            width=width,
            k_P=self.k_P,
            nonce_scope=self.nonce_scope,
        )

    @property
    def roles(self) -> tuple[str | None, ...]:
        """Sender role of each message of a trial (None = plain text)."""
        if self.design == "pairs":
            return PAIR_ROLES[self.pair]
        if self.sampler == "plain":
            return (None,)
        if self.sender_class:
            return (CLASS_SENDER[SenderClass(self.sender_class)].value,)
        return (self.role,)

    @property
    def condition(self) -> str | None:
        """Record `condition`: the arm name of a pair, the E25 class."""
        if self.design == "pairs":
            return self.name
        return self.sender_class or None


def resolve_arm(
    exp: RealExperiment,
    gen: GenerationSpec,
    name: str,
    overrides: Mapping[str, Any] | None = None,
) -> ArmSpec:
    """Merge experiment fields, block defaults, the arm and overrides.

    Tournament and tilt arms default to the experiment's `tournament`
    rounds and must equal them when the experiment sets them (the verify
    stage decodes with those rounds).

    Raises:
        ConfigError: Unknown arm or key, or an inconsistent arm.
    """
    if name not in gen.arms:
        raise ConfigError(f"{exp.experiment}: unknown arm {name!r}")
    spec = {
        "codeword": exp.codeword,
        "shares": exp.shares,
        "k_P": exp.k_P,
        "h": exp.h,
        **ARM_DEFAULTS,
        **gen.defaults,
    }
    for layer in (gen.arms[name], overrides or {}):
        unknown = sorted(set(layer) - ARM_KEYS)
        if unknown:
            raise ConfigError(f"{exp.experiment}/{name}: unknown {unknown}")
        spec |= layer
    if "sampler" not in spec or not spec["classes"]:
        raise ConfigError(f"{exp.experiment}/{name}: need sampler, classes")
    if spec["max_new_tokens"] is None:
        raise ConfigError(f"{exp.experiment}/{name}: need max_new_tokens")
    tour = spec["sampler"] in ("tournament", "tilt")
    t = exp.tournament
    exp_rounds = None if t is None else (t.n_A, t.n_O, t.n_P)
    rounds = spec["rounds"] if spec["rounds"] is not None else exp_rounds
    rounds = tuple(int(r) for r in rounds) if tour and rounds else ()
    if tour and exp_rounds is not None and rounds != exp_rounds:
        raise ConfigError(
            f"{exp.experiment}/{name}: rounds {rounds} != the experiment's "
            f"tournament {exp_rounds}"
        )
    arm = ArmSpec(
        name=name,
        sampler=spec["sampler"],
        design=spec["design"],
        codeword=spec["codeword"],
        shares=tuple(float(s) for s in spec["shares"]),
        k_P=int(spec["k_P"]),
        h=int(spec["h"]),
        nonce_scope=spec["nonce_scope"],
        prompt_skip=bool(spec["prompt_skip"]),
        classes=tuple(spec["classes"]),
        prompt_ids=tuple(spec["prompt_ids"]),
        prompts_per_class=spec["prompts_per_class"],
        samples_per_prompt=int(spec["samples_per_prompt"]),
        max_new_tokens=int(spec["max_new_tokens"]),
        batch_size=int(spec["batch_size"]),
        pair=spec["pair"],
        sender_class=spec["sender_class"],
        role=spec["role"],
        rounds=rounds,
        lam=None if spec["lam"] is None else float(spec["lam"]),
        tilt=spec["tilt"],
        keyset_mode=spec["keyset_mode"],
        followups=tuple(spec["followups"]),
    )
    _check_arm(exp.experiment, arm, spec["rounds"] is not None)
    return arm


def _check_arm(experiment: str, a: ArmSpec, has_rounds: bool) -> None:
    pairs, tour = a.design == "pairs", a.sampler in ("tournament", "tilt")
    problems = [
        (a.sampler not in SAMPLERS, f"sampler {a.sampler!r}"),
        (a.design not in DESIGNS, f"design {a.design!r}"),
        (a.codeword not in ("3x16", "4x12"), f"codeword {a.codeword!r}"),
        (pairs != (a.pair in PAIR_ROLES), f"pair {a.pair!r}"),
        (
            pairs and (a.pair == "unwatermarked") != (a.sampler == "plain"),
            "unwatermarked pairs <=> plain sampler",
        ),
        (
            (a.design == "dialogue") != (a.nonce_scope == "session"),
            "session scope <=> dialogue design",
        ),
        ((a.design == "dialogue") != bool(a.followups), "dialogue followups"),
        (
            a.design == "dialogue" and a.sampler != "ppw",
            "dialogues use the PPW sampler",
        ),
        (
            bool(a.sender_class)
            and (
                a.sender_class not in SENDER_CLASSES
                or a.design != "single"
                or a.sampler == "plain"
            ),
            f"sender_class {a.sender_class!r}",
        ),
        (a.role not in ("recipient", "colleague", "external"), "role"),
        (not a.prompt_skip and a.sampler == "plain", "plain text has no skip"),
        (
            (a.sampler == "tilt") != (a.lam is not None),
            "tilt needs a calibrated lam (plan R4); lam is tilt-only",
        ),
        (
            a.tilt is not None and (a.sampler != "tilt" or a.tilt not in TILTS),
            f"tilt {a.tilt!r}",
        ),
        (tour != bool(a.rounds) or (has_rounds and not tour), "rounds"),
        (a.keyset_mode not in ("cycle", "block"), "keyset_mode"),
        (
            min(a.samples_per_prompt, a.max_new_tokens, a.batch_size) < 1,
            "counts must be >= 1",
        ),
    ]
    bad = [what for fails, what in problems if fails]
    if bad:
        raise ConfigError(f"{experiment}/{a.name}: invalid {bad}")
    try:
        a.params  # noqa: B018
        if tour:
            TournamentConfig(*a.rounds)
    except (TypeError, ValueError) as err:
        raise ConfigError(f"{experiment}/{a.name}: {err}") from err


@dataclass(frozen=True)
class MessagePlan:
    """Everything one message (or dialogue) of a trial needs.

    Attributes:
        trial: Trial index.
        member: Index within a pair (0 otherwise).
        prompt: The (first) user prompt.
        sample_index: Repeat of the prompt.
        keyset: Key set index.
        sender: Sender role; None for plain text.
        record: Sender record row; None for plain text.
        nu_P: Private nonce (session nonce for dialogues); PPW only.
        nu_O: Org nonce; PPW only.
        seeds: Plain-sampling seed per turn (one for single messages).
        trial_seed: Seed of the trial RNG.
    """

    trial: int
    member: int
    prompt: PromptRecord
    sample_index: int
    keyset: int
    sender: str | None
    record: int | None
    nu_P: int | None
    nu_O: int | None
    seeds: tuple[int, ...]
    trial_seed: int


def plan_trial(
    exp: RealExperiment,
    arm: ArmSpec,
    prompts: Sequence[PromptRecord],
    trial: int,
    seed: int,
) -> list[MessagePlan]:
    """Plan the messages of one trial (draw order in the module docstring).

    Args:
        exp: Experiment (N, keysets).
        arm: Resolved arm.
        prompts: The arm's prompts.
        trial: Trial index.
        seed: The trial seed.

    Returns:
        One plan per message (two for pairs).
    """
    rng = np.random.Generator(np.random.PCG64(seed))
    n_p = len(prompts)
    block = trial // n_p if arm.keyset_mode == "block" else trial
    k_O = arm.params.k_O
    out: list[MessagePlan] = []
    record = None
    for member, sender in enumerate(arm.roles):
        nu_P = nu_O = None
        if sender is not None:
            if record is None or arm.pair != "same_record":
                record = (
                    sample_record_row(arm.sender_class, exp.N, rng)
                    if arm.sender_class
                    else int(rng.integers(0, exp.N))
                )
            if arm.sampler == "ppw":
                nu_P = int(rng.integers(0, 2**arm.k_P))
                nu_O = int(rng.integers(0, 2**k_O))
        n_seeds = 1 + len(arm.followups)
        seeds = tuple(int(rng.integers(0, 2**63)) for _ in range(n_seeds))
        out.append(
            MessagePlan(
                trial=trial,
                member=member,
                prompt=prompts[trial % n_p],
                sample_index=trial // n_p,
                keyset=keyset_of(block, exp.keysets),
                sender=sender,
                record=record if sender is not None else None,
                nu_P=nu_P,
                nu_O=nu_O,
                seeds=seeds,
                trial_seed=seed,
            )
        )
    return out


def select_arm_prompts(
    gen: GenerationSpec, arm: ArmSpec
) -> tuple[list[PromptRecord], list[str]]:
    """Return the arm's prompts and follow-up texts.

    Raises:
        ConfigError: Hash mismatch or unknown prompt ids.
    """
    path = ROOT / gen.prompts_file
    prompts = select_prompts(
        path, gen.prompts_sha256, list(arm.classes), arm.prompts_per_class
    )
    by_id = {r.id: r for r in load_prompts(path)}
    missing = [i for i in (*arm.prompt_ids, *arm.followups) if i not in by_id]
    chosen = {r.id for r in prompts}
    if missing or not set(arm.prompt_ids) <= chosen:
        raise ConfigError(f"{arm.name}: unknown or off-class ids {missing}")
    if arm.prompt_ids:
        prompts = [by_id[i] for i in arm.prompt_ids]
    return prompts, [by_id[i].prompt for i in arm.followups]


@cache
def _keyring(master: bytes, keyset: int, role: str) -> KeyRing:
    return keyset_keyring(master, keyset, Role(role))


@cache
def _tables(master: bytes, keyset: int, role: str) -> np.ndarray:
    return feistel_tables(_keyring(master, keyset, role).K_R)


def address_of(master: bytes, m: MessagePlan) -> int | None:
    """Address `pi_KR(record)` of the sender record; None for plain text."""
    if m.sender is None:
        return None
    return int(permute(_tables(master, m.keyset, m.sender), m.record))


TruthFn = Callable[[int, Sequence[int]], MessageTruth]


@dataclass(frozen=True)
class _CellContext:
    exp: RealExperiment
    arm: ArmSpec
    entry: ModelEntry
    tokenizer: Any
    master: bytes
    special: frozenset[int]
    shard: int


def _make_chooser(
    ctx: _CellContext,
    msgs: Sequence[MessagePlan],
    prompt_ids: Sequence[Sequence[int]],
) -> tuple[Chooser, TruthFn]:
    arm, p, special = ctx.arm, ctx.arm.params, ctx.special
    if arm.sampler == "plain":

        def plain(r: int, ids: Sequence[int]) -> MessageTruth:
            keys = _keyring(ctx.master, msgs[r].keyset, "recipient")
            return plain_truth(ids, keys, p, special)

        return multinomial_chooser, plain
    states = []
    for m in msgs:
        keys = _keyring(ctx.master, m.keyset, m.sender)
        rng = np.random.default_rng(m.seeds[0])
        addr = address_of(ctx.master, m)
        if arm.sampler == "ppw":
            states.append(
                start_message(
                    keys,
                    p,
                    addr,
                    rng,
                    nu_P=m.nu_P,
                    nu_O=m.nu_O,
                    special_ids=special,
                )
            )
        else:
            cfg = TournamentConfig(*arm.rounds)
            states.append(
                TournamentState(keys, p, cfg, addr, rng, special_ids=special)
            )
    primed = [
        0 if arm.prompt_skip else prime_prompt_context(s, ids)
        for s, ids in zip(states, prompt_ids, strict=True)
    ]
    if arm.sampler == "ppw":
        chooser = PPWChooser(states, primed)
        return chooser, lambda r, _: ppw_truth(chooser, r, special)
    tourn = TournamentChooser(states, arm.lam, primed)
    return tourn, lambda r, _: tournament_truth(tourn, r, special)


def _record(
    ctx: _CellContext,
    m: MessagePlan,
    batch: GenBatch,
    row: int,
    truth: MessageTruth,
    batch_index: int,
    turn: int = 0,
) -> GenerationRecord:
    arm, exp, entry = ctx.arm, ctx.exp, ctx.entry
    ids = batch.ids[row]
    rt = roundtrip(ctx.tokenizer, ids, ctx.special)
    unit = f"{exp.experiment}/{entry.key}/{arm.name}/{m.trial}"
    return GenerationRecord(
        gen_id=f"{unit}/{m.member}/{turn}",
        experiment=exp.experiment,
        model_key=entry.key,
        model_revision=entry.revision,
        arm=arm.name,
        sampler=arm.sampler,
        trial=m.trial,
        member=m.member,
        turn_idx=turn,
        session_id=unit if arm.design == "dialogue" else None,
        condition=arm.condition,
        shard=ctx.shard,
        prompt_id=m.prompt.id,
        content_class=m.prompt.cls,
        sample_index=m.sample_index,
        keyset=m.keyset,
        sender=m.sender,
        true_record=m.record,
        true_address=address_of(ctx.master, m),
        nonce_P=m.nu_P,
        nonce_O=m.nu_O,
        codeword=arm.codeword,
        h=arm.h,
        k_P=arm.k_P,
        shares=arm.shares,
        nonce_scope=arm.nonce_scope,
        prompt_skip=arm.prompt_skip,
        rounds=arm.rounds,
        lam=arm.lam,
        trial_seed=m.trial_seed,
        plain_seed=m.seeds[turn],
        prompt_ids=tuple(batch.prompt_ids[row]),
        prompt_tail=tuple(batch.prompt_ids[row][-arm.h :]),
        gen_token_ids=tuple(ids),
        n_tokens=len(ids),
        hit_eos=batch.hit_eos[row],
        text=rt.text,
        retok_ids=rt.retok_ids,
        n_observed=len(rt.retok_ids),
        roundtrip_ok=rt.ok,
        roundtrip_first_diff=rt.first_diff,
        layers=truth.layers,
        chunk=truth.chunk,
        scored=truth.scored,
        entropy=tuple(batch.entropy[row]),
        sum_p2=tuple(batch.sum_p2[row]),
        batch_index=batch_index,
        batch_rows=len(batch.ids),
        time_total_ms=1e3 * batch.seconds_total,
        time_sampler_ms=1e3 * batch.seconds_sampler,
        time_stats_ms=1e3 * batch.seconds_stats,
    )


def generate_cell(
    model: Any,
    ctx: _CellContext,
    msgs: Sequence[MessagePlan],
    followups: Sequence[str],
) -> list[GenerationRecord]:
    """Generate every planned message of the cell in decode batches."""
    arm, entry, tok = ctx.arm, ctx.entry, ctx.tokenizer
    records = []
    for b, start in enumerate(range(0, len(msgs), arm.batch_size)):
        part = msgs[start : start + arm.batch_size]
        if arm.design == "dialogue":
            records += _dialogue_batch(model, ctx, part, followups, b)
            continue
        prompt_ids = [
            render_prompt_ids(tok, entry, m.prompt.prompt) for m in part
        ]
        chooser, truth_fn = _make_chooser(ctx, part, prompt_ids)
        batch = generate(
            model,
            prompt_ids,
            arm.max_new_tokens,
            chooser,
            [m.seeds[0] for m in part],
            entry.eos_ids,
            real_vocab_size=entry.real_vocab_size,
        )
        records += [
            _record(ctx, m, batch, r, truth_fn(r, batch.ids[r]), b)
            for r, m in enumerate(part)
        ]
        logger.info("{} batch {}: {} messages", arm.name, b, len(part))
    return records


def _dialogue_batch(
    model: Any,
    ctx: _CellContext,
    part: Sequence[MessagePlan],
    followups: Sequence[str],
    b: int,
) -> list[GenerationRecord]:
    p, special = ctx.arm.params, ctx.special
    sessions = [new_session(p, nu_P=m.nu_P, nu_O=m.nu_O) for m in part]
    choosers: list[PPWChooser] = []

    def start_turn(turn: int, _: list[list[int]]) -> tuple[Chooser, list[int]]:
        states = [
            start_message(
                _keyring(ctx.master, m.keyset, m.sender),
                p,
                address_of(ctx.master, m),
                np.random.default_rng(m.seeds[turn]),
                session=s,
                special_ids=special,
            )
            for m, s in zip(part, sessions, strict=True)
        ]
        choosers.append(PPWChooser(states))
        return choosers[-1], [m.seeds[turn] for m in part]

    turns = generate_dialogues(
        model,
        ctx.tokenizer,
        ctx.entry,
        [[m.prompt.prompt, *followups] for m in part],
        ctx.arm.max_new_tokens,
        start_turn,
    )
    return [
        _record(ctx, m, batch, r, ppw_truth(choosers[t], r, special), b, t)
        for t, batch in enumerate(turns)
        for r, m in enumerate(part)
    ]


def _mean(x: Sequence[float]) -> float | None:
    return float(np.mean(x)) if len(x) else None


def cell_metrics(
    records: Sequence[GenerationRecord],
    tokenizer: Any,
    special: frozenset[int],
    lengths: Sequence[int],
    openings: int,
) -> dict[str, Any]:
    """Summaries of a cell's generations (rates are recomputed downstream)."""
    n_tok = np.array([r.n_tokens for r in records])
    ent = [h for r in records for h in r.entropy]
    opening = [h for r in records for h in r.entropy[:openings]]
    evid = [
        (h - 1.0 + s) / math.log(2.0)
        for r in records
        for h, s in zip(r.entropy, r.sum_p2, strict=True)
    ]
    layers = "".join(r.layers for r in records)
    at = {}
    for n in lengths:
        used = [r for r in records if r.n_tokens >= n]
        ok = [
            roundtrip(tokenizer, r.gen_token_ids[:n], special).ok for r in used
        ]
        at[str(n)] = {
            "n_used": len(used),
            "n_short": len(records) - len(used),
            "roundtrip_rate": _mean(ok),
        }
    batches = {(r.turn_idx, r.batch_index): r for r in records}.values()
    total = sum(r.time_total_ms for r in batches) / 1e3
    sampler = sum(r.time_sampler_ms for r in batches) / 1e3
    stats = sum(r.time_stats_ms for r in batches) / 1e3
    model_s = total - sampler - stats
    return {
        "n_messages": len(records),
        "n_trials": len({r.trial for r in records}),
        "n_tokens": {
            "mean": _mean(n_tok),
            "sd": float(n_tok.std()) if n_tok.size else None,
            "min": int(n_tok.min()) if n_tok.size else None,
            "max": int(n_tok.max()) if n_tok.size else None,
        },
        "n_observed_mean": _mean([r.n_observed for r in records]),
        "hit_eos_rate": _mean([r.hit_eos for r in records]),
        "roundtrip_rate": _mean([r.roundtrip_ok for r in records]),
        "at_length": at,
        "entropy_nats_mean": _mean(ent),
        "openings_entropy_nats_mean": _mean(opening),
        "evidence_bits_mean": _mean(evid),
        "layer_fraction": {
            c: layers.count(c) / len(layers) for c in sorted(set(layers))
        }
        if layers
        else {},
        "scored_fraction": _mean([s for r in records for s in r.scored]),
        "timing_s": {
            "total": total,
            "sampler": sampler,
            "stats": stats,
            "model": model_s,
            "sampler_over_model": sampler / model_s if model_s > 0 else None,
        },
    }


def calibrated_lam(
    run_dir: Path,
    source: Mapping[str, Any],
    tilt: str | None,
    rounds: Sequence[int],
    entry: ModelEntry,
    experiments_dir: Path,
) -> tuple[float, dict[str, Any]]:
    """Return the replay-calibrated tilt lambda (plan R4) and its source.

    Args:
        run_dir: This run-set's light dir.
        source: `{stage, experiment, arm (default 'main')}` of the replay
            calibration.
        tilt: Calibration target (`TILTS`).
        rounds: The tilt arm's rounds (n_A, n_O, n_P).
        entry: The generator; must be the replay bank's model.
        experiments_dir: Directory of the experiment configs.

    Raises:
        ConfigError: Bad source or target, no done replay cell, a missing
            value, cells that disagree, or a replay calibration of other
            rounds or another model.
    """
    unknown = sorted(set(source) - {"stage", "experiment", "arm"})
    if unknown or not {"stage", "experiment"} <= set(source):
        raise ConfigError(f"tilt_calibration {dict(source)}: bad keys")
    if tilt not in TILTS:
        raise ConfigError(f"tilt arm needs tilt in {TILTS}, got {tilt!r}")
    name = str(source.get("arm", "main"))
    src, src_sha = xio.load_experiment(
        experiments_dir / f"{source['experiment']}.yaml"
    )
    try:
        src_arm = src.arm(name)
    except KeyError as err:
        raise ConfigError(f"{src.experiment} has no arm {name!r}") from err
    if src_arm.sampler != "tilt" or src_arm.rounds != tuple(rounds):
        raise ConfigError(
            f"{src.experiment}/{name}: {src_arm.sampler} rounds "
            f"{src_arm.rounds} do not calibrate tilt rounds {tuple(rounds)}"
        )
    lams, cells = set(), {}
    for d in stage_cells(run_dir, str(source["stage"]), src.experiment):
        path, sha = manifest_output(d, "metrics.json")
        if sha256_file(path) != sha:
            raise ConfigError(f"{path} differs from its manifest")
        m = json.loads(path.read_text())
        bank = m.get("bank") or {}
        if (bank.get("hub_id"), bank.get("revision")) != (
            entry.hub_id,
            entry.revision,
        ):
            raise ConfigError(
                f"{d}: calibrated on {bank.get('hub_id')}@"
                f"{bank.get('revision')}, not {entry.hub_id}@{entry.revision}"
            )
        try:
            lams.add(float(m["calibration"][name]["lambda"][tilt]))
        except (KeyError, TypeError) as err:
            raise ConfigError(f"{d}: no calibrated lambda {tilt}") from err
        cells[str(d)] = sha
    if len(lams) != 1:
        raise ConfigError(f"replay cells disagree on lambda {tilt}: {lams}")
    lam = lams.pop()
    if not math.isfinite(lam) or lam <= 0:
        raise ConfigError(f"calibrated lambda {tilt}={lam} is not > 0")
    return lam, {
        "experiment": src.experiment,
        "experiment_sha256": src_sha,
        "arm": name,
        "tilt": tilt,
        "lam": lam,
        "metrics_sha256": cells,
    }


def run_identity(
    cfg: CellConfig,
    exp: RealExperiment,
    gen: GenerationSpec,
    arm: ArmSpec,
    entry: ModelEntry,
) -> dict[str, Any]:
    """Everything that changes this cell's generations or metrics."""
    p = cfg.params
    return {
        "stage": "realgen",
        "run_set_id": cfg.run_set_id,
        "experiment": exp.experiment,
        "keysets": exp.keysets,
        "N": exp.N,
        "lengths": list(exp.lengths),
        "openings": exp.openings,
        "prompts_sha256": gen.prompts_sha256,
        "seed": exp.seed,
        "arm": asdict(arm),
        "model": {
            k: v for k, v in asdict(entry).items() if k != "generic_user"
        },
        "temperature": 1.0,
        "prf": arm.params.prf,
        "device": p.get("device", "cuda"),
        "shard": p["shard"],
        "num_shards": p["num_shards"],
        "max_trials": p.get("max_trials"),
    }


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _load(entry: ModelEntry, device: str) -> tuple[Any, Any]:
    if device.startswith("cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError(f"device {device} requested but no CUDA")
        budget = os.environ.get("LAB_GPU_MEM_GB")
        if budget:
            total = torch.cuda.get_device_properties(device).total_memory
            frac = min(1.0, float(budget) * 2**30 / total)
            torch.cuda.set_per_process_memory_fraction(frac, device)
    try:
        return load_model(entry, device)
    except torch.cuda.OutOfMemoryError as err:
        raise GpuContendedError(f"model load: {err}") from err


def run(cfg: CellConfig) -> None:
    """Generate one (experiment, model, arm, shard) cell; manifest last."""
    if cfg.paths is None:
        raise ConfigError("ppw_realgen needs cell paths")
    p = cfg.params
    missing = [k for k in PARAMS if k not in p]
    if missing:
        raise ConfigError(f"ppw_realgen params missing {missing}")
    exp_dir = p.get("experiments_dir", EXPERIMENTS_DIR)
    exp_file = f"{exp_dir}/{p['experiment']}"
    exp_path = ROOT / f"{exp_file}.yaml"
    exp, gen = load_experiment(exp_path, p["experiment"])
    if p["model_key"] not in exp.models:
        raise ConfigError(f"{exp.experiment}: model {p['model_key']!r} not in")
    entry = model_entry(ROOT / gen.models_file, p["model_key"])
    overrides = dict(p.get("arm_overrides") or {})
    raw_arm = {**gen.defaults, **gen.arms.get(p["arm"], {}), **overrides}
    lam_source = None
    if (
        raw_arm.get("sampler") == "tilt"
        and raw_arm.get("lam") is None
        and p.get("tilt_calibration")
    ):
        t = exp.tournament
        rounds = raw_arm.get("rounds") or (
            (t.n_A, t.n_O, t.n_P) if t is not None else ()
        )
        overrides["lam"], lam_source = calibrated_lam(
            cfg.paths.cell_nfs.parents[1],
            p["tilt_calibration"],
            raw_arm.get("tilt"),
            rounds,
            entry,
            ROOT / exp_dir,
        )
    arm = resolve_arm(exp, gen, p["arm"], overrides)
    if "batch_size" in p:
        arm = replace(arm, batch_size=int(p["batch_size"]))
    master = master_secret(exp.seed)
    prompts, followups = select_arm_prompts(gen, arm)
    n_trials = len(prompts) * arm.samples_per_prompt
    if p.get("max_trials") is not None:
        n_trials = min(n_trials, int(p["max_trials"]))
    try:
        trials = shard_range(n_trials, int(p["shard"]), int(p["num_shards"]))
    except ValueError as err:
        raise ConfigError(str(err)) from err
    ident = run_identity(cfg, exp, gen, arm, entry)
    nfs = cfg.paths.cell_nfs
    if check_identity(nfs, ident):
        logger.info("cell {} already done; skip", cfg.cell_id)
        return
    _seed_everything(exp.seed)
    device = p.get("device", "cuda")
    cuda = device.startswith("cuda")
    model, tokenizer = _load(entry, device)
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    gen_key = {"model": entry.key, "arm": arm.name}
    msgs = [
        m
        for i in trials
        for m in plan_trial(
            exp,
            arm,
            prompts,
            i,
            trial_seed(cfg.run_set_id, exp.experiment, gen_key, i),
        )
    ]
    special = frozenset(tokenizer.all_special_ids) | frozenset(entry.eos_ids)
    ctx = _CellContext(
        exp, arm, entry, tokenizer, master, special, int(p["shard"])
    )
    records = generate_cell(model, ctx, msgs, followups)
    gen_path = write_generations(nfs / GENERATIONS, records)
    jsonl_path = nfs / GENERATIONS_JSONL
    write_jsonl(jsonl_path, [asdict(r) for r in records])
    metrics = {
        **cell_metrics(records, tokenizer, special, exp.lengths, exp.openings),
        "experiment": exp.experiment,
        "arm": arm.name,
        "model_key": entry.key,
        "trial_range": [trials.start, trials.stop],
        "gpu": torch.cuda.get_device_name(device) if cuda else "cpu",
        "node": os.environ.get("LAB_NODE", socket.gethostname()),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "peak_mem_reserved_gib": (
            torch.cuda.max_memory_reserved() / 2**30 if cuda else None
        ),
    }
    metrics_path = nfs / "metrics.json"
    atomic_write_json(metrics_path, metrics)
    write_manifest(
        nfs,
        cfg,
        ident,
        [gen_path, jsonl_path, metrics_path],
        inputs={
            "experiment_file": f"{exp_file}.yaml",
            "experiment_sha256": sha256_file(exp_path),
            "prompts_file": gen.prompts_file,
            "prompts_sha256": gen.prompts_sha256,
            "models_file": gen.models_file,
            "models_sha256": sha256_file(ROOT / gen.models_file),
            "model": entry.hub_id,
            "revision": entry.revision,
            "tilt_calibration": lam_source,
        },
    )
    logger.info(
        "cell {} done: {} messages, roundtrip {}",
        cfg.cell_id,
        len(records),
        metrics["roundtrip_rate"],
    )
