"""PPW experiment configs: validation, decision cells, shards, trial seeds.

One file per experiment, `configs/ppw/experiments/<EXX>.yaml`, holds the
protocol of one draft table (workspace notes `20261006_ppw_experiments.md`
§8-9). This module does no IO: the caller parses the YAML and passes the
mapping to `parse_experiment`, which returns frozen dataclasses or raises
`ExperimentConfigError`.

Top-level keys: `experiment` (id, e.g. E01, E23r, E13q25), `table`,
`regime` (replay | real | null), `N` (records per owner DB, 100000),
`keysets` (20), `seed` (key master seed, 0), `notes`, `calibration`
({trials, n}: separate-seed calibration split for weighted rounds and
tilt), `tilt_targets` ({weak, default}: replay perplexity ratios),
`tilt_strong_factor`, `options` and `generation` (free-form,
regime-specific blocks not interpreted here), `arms`. Real regime only:
`generations` (experiment whose texts are verified; default itself),
`scopes` (nonce scopes of dialogues), `tournament` ({n_A, n_O, n_P} of
tournament texts), `analyses` (`REAL_ANALYSES`) and `openings`
(generated tokens of the entropy openings). Per-arm keys, set at
the top level and overridden per entry of `arms` (each with a `name`;
default one arm `main`): `sampler` (ppw | tournament | tilt | plain),
`codeword` (3x16 | 4x12, or a list), `shares`, `k_P`, `h` (int or list),
`verifiers` (text | lr | match | dual for PPW; binomial_db | binomial_blind
for the tournament detectors), `lengths` or `compositions` (segments
`<O|C|E|H|F><n>` joined by `+`: owner, colleague, external, human,
foreign; real arms may leave both empty = whole messages), `writer`
(code of the single writer of `lengths`, O), `text_types`,
`trials_per_cell`, `edits` ({kind: token | word, rates}), `scan` (bool
or [whole, scan]), `hmm`, `models`, `prefixes` (generic |
true | empty), `org_mode` (shared | token), `private`, `rounds` ([n_A,
n_O, n_P]), `weightings` (unweighted | weighted), `tilts` (weak | default
| strong), `bank_classes`, `class_banks` ({name: [classes]}), `paired`.
Replay arms are checked for consistency (PPW statistics with the ppw
sampler, binomial detectors iff a tournament arm has private rounds);
real and null arms only for known values.

A decision cell is one point of an arm's factor grid (`AXES`). Paired
axes (`DEFAULT_PAIRED` plus the arm's `paired`) do not enter the
generation key, so every trial's text is drawn once and evaluated in all
of their cells with common random numbers (notes E01, E02, E07). Trial
seeds are `BLAKE2b(run_set_id, experiment, cell, trial)` over canonical
JSON, with `cell` the generation key (§4.2) [novel encoding].
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from numbers import Real
from typing import Any

import numpy as np

from senior_design_ai_safety.ppw.params import NONCE_SCOPES, PPWParams
from senior_design_ai_safety.ppw.tournament import TournamentConfig

REGIMES = ("replay", "real", "null")
SAMPLERS = ("ppw", "tournament", "tilt", "plain")
PPW_STATISTICS = ("text", "lr", "match", "dual")
BINOMIAL_VERIFIERS = ("binomial_db", "binomial_blind")
VERIFIERS = PPW_STATISTICS + BINOMIAL_VERIFIERS
CODEWORDS = {"3x16": (3, 16), "4x12": (4, 12)}
PREFIXES = ("generic", "true", "empty")
MODES = ("whole", "scan")
WEIGHTINGS = ("unweighted", "weighted")
TILTS = ("weak", "default", "strong")
EDIT_KINDS = ("token", "word")
ORG_MODES = ("shared", "token")
REAL_ANALYSES = ("match_win", "entropy", "regeneration", "relationship")
WRITERS = {
    "O": "owner",
    "C": "colleague",
    "E": "external",
    "H": "human",
    "F": "foreign",
}
AXES = (
    "arm",
    "bank_class",
    "model",
    "codeword",
    "h",
    "rounds",
    "tilt",
    "composition",
    "n",
    "edit_rate",
    "verifier",
    "weighting",
    "mode",
    "prefix",
    "org_mode",
)
DEFAULT_PAIRED = frozenset(
    {"verifier", "mode", "edit_rate", "weighting", "prefix"}
)
DEFAULT_N = 100_000
DEFAULT_KEYSETS = 20
DEFAULT_SHARES = (0.25, 0.25, 0.5)
_TOP_KEYS = frozenset(
    {
        "experiment",
        "table",
        "regime",
        "N",
        "keysets",
        "seed",
        "notes",
        "arms",
        "calibration",
        "tilt_targets",
        "tilt_strong_factor",
        "options",
        "generation",
    }
)
_REAL_KEYS = frozenset(
    {"generations", "scopes", "tournament", "analyses", "openings"}
)
_ARM_KEYS = frozenset(
    {
        "sampler",
        "codeword",
        "shares",
        "k_P",
        "h",
        "verifiers",
        "lengths",
        "compositions",
        "writer",
        "text_types",
        "trials_per_cell",
        "edits",
        "scan",
        "hmm",
        "models",
        "prefixes",
        "org_mode",
        "private",
        "rounds",
        "weightings",
        "tilts",
        "bank_classes",
        "class_banks",
        "paired",
    }
)
_EXPERIMENT_ID = re.compile(r"E\d{2}[a-z0-9]*")
_ARM_NAME = re.compile(r"[a-z][a-z0-9_]*")
_SEGMENT = re.compile(r"([OCEHF])([1-9]\d*)")
_SEED_PERSON = b"ppw1.trial"
_MASTER_PERSON = b"ppw1.master"


class ExperimentConfigError(ValueError):
    """An experiment config is malformed or inconsistent."""


@dataclass(frozen=True)
class EditSpec:
    """Edits applied to each base text, paired across rates.

    Attributes:
        kind: 'token' (replay mixed token edits) or 'word' (real text).
        rates: Edit rates in [0, 1].
    """

    kind: str
    rates: tuple[float, ...]


@dataclass(frozen=True)
class Calibration:
    """Separate-seed calibration split (weighted rounds, tilt lambda).

    Attributes:
        trials: Calibration trials per arm.
        n: Tokens per calibration trial.
    """

    trials: int
    n: int


@dataclass(frozen=True)
class Arm:
    """One sub-study of an experiment with its effective settings.

    Attributes:
        name: Arm name ('main' without `arms`).
        sampler: 'ppw', 'tournament', 'tilt' or 'plain'.
        codewords: Codeword configurations ('3x16', '4x12'); empty unless
            the sampler is ppw.
        shares: Layer shares (f_A, f_O, f_P).
        k_P: Private nonce bits.
        hs: Context widths.
        verifiers: Verifier statistics or tournament detectors.
        lengths: Token counts n (empty with compositions).
        compositions: Replay segment strings (empty with lengths).
        writer: Writer code of single-writer texts.
        text_types: Free-form text types (real and null regimes).
        trials_per_cell: Trials per decision cell.
        edits: Paired edits, or None.
        modes: Verification modes ('whole', 'scan').
        hmm: Span localization and splice authority metrics.
        models: Generator / scorer model keys.
        prefixes: Scoring prefixes.
        org_mode: Org layer mode of the senders and the recipient.
        private: Whether the private layer is decoded.
        rounds: Tournament rounds (n_A, n_O, n_P), or None.
        weightings: Tournament detector weightings.
        tilts: Tilt strengths.
        bank_classes: Content classes of the bank; None = all.
        class_banks: (name, classes) sub-banks forming the bank_class
            axis.
        paired: Axes sharing each trial's generated text.
    """

    name: str
    sampler: str
    codewords: tuple[str, ...]
    shares: tuple[float, float, float]
    k_P: int
    hs: tuple[int, ...]
    verifiers: tuple[str, ...]
    lengths: tuple[int, ...]
    compositions: tuple[str, ...]
    writer: str
    text_types: tuple[str, ...]
    trials_per_cell: int
    edits: EditSpec | None
    modes: tuple[str, ...]
    hmm: bool
    models: tuple[str, ...]
    prefixes: tuple[str, ...]
    org_mode: str
    private: bool
    rounds: tuple[int, int, int] | None
    weightings: tuple[str, ...]
    tilts: tuple[str, ...]
    bank_classes: tuple[str, ...] | None
    class_banks: tuple[tuple[str, tuple[str, ...]], ...]
    paired: frozenset[str]

    def classes_of(self, bank_class: str | None) -> tuple[str, ...] | None:
        """Return the bank classes of a cell (its sub-bank or the arm's)."""
        if bank_class is None:
            return self.bank_classes
        return dict(self.class_banks)[bank_class]


@dataclass(frozen=True)
class ExperimentConfig:
    """A validated experiment config.

    Attributes:
        experiment: Experiment id.
        table: Draft table or quantity reproduced.
        regime: 'replay', 'real' or 'null'.
        arms: Sub-studies, in file order.
        N: Records per owner DB.
        keysets: Key sets; trial i uses key set `i mod keysets`.
        seed: Master seed of every experiment key.
        notes: Free text.
        calibration: Calibration split, or None.
        tilt_targets: (strength, replay perplexity ratio) pairs.
        tilt_strong_factor: Strong lambda as a multiple of default.
        options_json: Canonical JSON of the free-form `options`.
        generation_json: Canonical JSON of the free-form `generation`.
        generations: Experiment whose texts are verified (real regime).
        scopes: Nonce scopes of accumulated dialogues (real regime).
        tournament: (n_A, n_O, n_P) of tournament texts, or None.
        analyses: Extra real-regime analyses (`REAL_ANALYSES`).
        openings: Generated tokens of the entropy openings, or None.
    """

    experiment: str
    table: str
    regime: str
    arms: tuple[Arm, ...]
    N: int = DEFAULT_N
    keysets: int = DEFAULT_KEYSETS
    seed: int = 0
    notes: str = ""
    calibration: Calibration | None = None
    tilt_targets: tuple[tuple[str, float], ...] = ()
    tilt_strong_factor: float | None = None
    options_json: str = "{}"
    generation_json: str = "{}"
    generations: str | None = None
    scopes: tuple[str, ...] = ()
    tournament: tuple[int, int, int] | None = None
    analyses: tuple[str, ...] = ()
    openings: int | None = None

    def arm(self, name: str) -> Arm:
        """Return the arm called `name`."""
        for a in self.arms:
            if a.name == name:
                return a
        raise KeyError(name)

    @property
    def options(self) -> dict[str, Any]:
        """The free-form options (a fresh copy)."""
        return json.loads(self.options_json)

    @property
    def generation(self) -> dict[str, Any]:
        """The free-form generation block (a fresh copy)."""
        return json.loads(self.generation_json)


@dataclass(frozen=True)
class Cell:
    """One decision cell: a point of an arm's factor grid.

    Attributes:
        arm: Arm name.
        items: (axis, value) pairs in `AXES` order.
        paired: Axes left out of the generation key.
    """

    arm: str
    items: tuple[tuple[str, Any], ...]
    paired: frozenset[str]

    @property
    def factors(self) -> dict[str, Any]:
        """The cell's factors (record field `cell`)."""
        return dict(self.items)

    @property
    def gen(self) -> dict[str, Any]:
        """The generation key: factors without the paired axes."""
        return {k: v for k, v in self.items if k not in self.paired}


@dataclass(frozen=True)
class GenerationUnit:
    """Decision cells sharing each trial's generated text.

    Attributes:
        arm: Arm name.
        gen: (axis, value) pairs of the generation key.
        cells: Decision cells, in grid order.
    """

    arm: str
    gen: tuple[tuple[str, Any], ...]
    cells: tuple[Cell, ...]

    @property
    def gen_dict(self) -> dict[str, Any]:
        """The generation key as a dict (the seed's `cell`)."""
        return dict(self.gen)


def _fail(msg: str) -> ExperimentConfigError:
    return ExperimentConfigError(msg)


def _int(value: Any, name: str, lo: int, hi: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int | np.integer):
        raise _fail(f"{name} must be an int, got {value!r}")
    v = int(value)
    if v < lo or (hi is not None and v > hi):
        raise _fail(f"{name}={v} outside [{lo}, {hi}]")
    return v


def _real(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise _fail(f"{name} must be a number, got {value!r}")
    v = float(value)
    if not math.isfinite(v):
        raise _fail(f"{name} must be finite, got {v}")
    return v


def _str(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value:
        raise _fail(f"{name} must be a non-empty string, got {value!r}")
    return value


def _bool(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise _fail(f"{name} must be a bool, got {value!r}")
    return value


def _seq(value: Any, name: str) -> list[Any]:
    if isinstance(value, str | bytes | Mapping) or not isinstance(
        value, Sequence
    ):
        raise _fail(f"{name} must be a list, got {value!r}")
    return list(value)


def _unique(items: list[Any], name: str) -> tuple[Any, ...]:
    if len(set(items)) != len(items):
        raise _fail(f"{name} has duplicates: {items}")
    return tuple(items)


def _choices(
    value: Any, name: str, allowed: Sequence[str], scalar_ok: bool = False
) -> tuple[str, ...]:
    scalar = scalar_ok and isinstance(value, str)
    items = [value] if scalar else _seq(value, name)
    for v in items:
        if v not in allowed:
            raise _fail(f"{name}: {v!r} not in {tuple(allowed)}")
    return _unique(items, name)


def _ints(
    value: Any, name: str, lo: int, scalar_ok: bool = False
) -> tuple[int, ...]:
    scalar = scalar_ok and not isinstance(value, list | tuple)
    items = [value] if scalar else _seq(value, name)
    return _unique([_int(v, name, lo) for v in items], name)


def _mapping(value: Any, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise _fail(f"{name} must be a mapping, got {value!r}")
    return value


def parse_composition(spec: str) -> tuple[tuple[str, int], ...]:
    """Parse a replay composition such as 'O75+H60+O75'.

    Args:
        spec: Segments `<code><n>` joined by '+'; codes are `WRITERS` keys.

    Returns:
        (writer code, tokens) per segment, in text order.

    Raises:
        ExperimentConfigError: If a segment is malformed.
    """
    if not isinstance(spec, str) or not spec:
        raise _fail(f"composition must be a non-empty string, got {spec!r}")
    out = []
    for part in spec.split("+"):
        m = _SEGMENT.fullmatch(part)
        if m is None:
            raise _fail(f"bad segment {part!r} in composition {spec!r}")
        out.append((m.group(1), int(m.group(2))))
    return tuple(out)


def composition_length(spec: str) -> int:
    """Return the total tokens of a composition."""
    return sum(n for _, n in parse_composition(spec))


def _parse_edits(value: Any, regime: str) -> EditSpec | None:
    if value is None:
        return None
    raw = _mapping(value, "edits")
    extra = set(raw) - {"kind", "rates"}
    if extra:
        raise _fail(f"edits: unknown keys {sorted(extra)}")
    kind = raw.get("kind")
    if kind not in EDIT_KINDS:
        raise _fail(f"edits.kind {kind!r} not in {EDIT_KINDS}")
    if (kind == "token") != (regime == "replay"):
        raise _fail(f"{kind} edits do not apply to the {regime} regime")
    rates = [_real(q, "edits.rates") for q in _seq(raw.get("rates"), "rates")]
    if not rates or any(not 0.0 <= q <= 1.0 for q in rates):
        raise _fail(f"edits.rates must be non-empty in [0, 1]: {rates}")
    return EditSpec(kind, _unique(rates, "edits.rates"))


def _parse_modes(value: Any) -> tuple[str, ...]:
    if isinstance(value, bool):
        return ("whole", "scan") if value else ("whole",)
    modes = _choices(value, "scan", MODES)
    if not modes:
        raise _fail("scan modes must be non-empty")
    return modes


def _parse_classes(value: Any, name: str) -> tuple[str, ...]:
    classes = [_str(c, name) for c in _seq(value, name)]
    if not classes:
        raise _fail(f"{name} must be non-empty")
    return _unique(classes, name)


def _check_params(arm: Arm) -> None:
    for cw in arm.codewords or (None,):
        for h in arm.hs:
            try:
                params_for(arm, cw, h)
            except (TypeError, ValueError) as err:
                raise _fail(
                    f"arm {arm.name}: invalid PPW parameters: {err}"
                ) from err


def _parse_verifiers(
    raw: Mapping[str, Any],
    name: str,
    regime: str,
    sampler: str,
    rounds: tuple[int, ...] | None,
) -> tuple[str, ...]:
    private = rounds is not None and rounds[2] > 0
    default = ["binomial_db"] if regime == "replay" and private else []
    verifiers = _choices(raw.get("verifiers", default), "verifiers", VERIFIERS)
    if regime != "replay":
        return verifiers
    if sampler == "ppw":
        ok = bool(verifiers) and set(verifiers) <= set(PPW_STATISTICS)
    else:
        ok = set(verifiers) <= set(BINOMIAL_VERIFIERS)
        ok = ok and bool(verifiers) == private
    if not ok:
        raise _fail(
            f"arm {name}: replay {sampler} arms need "
            + (
                "PPW statistics"
                if sampler == "ppw"
                else "binomial verifiers iff n_P > 0"
            )
            + f", got {list(verifiers)}"
        )
    return verifiers


def _parse_arm(name: str, raw: Mapping[str, Any], regime: str) -> Arm:
    sampler = raw.get("sampler", "ppw")
    if sampler not in SAMPLERS:
        raise _fail(f"sampler {sampler!r} not in {SAMPLERS}")
    if regime == "replay" and sampler == "plain":
        raise _fail("replay arms need a watermark sampler")
    ppw = sampler == "ppw"
    tour = sampler in ("tournament", "tilt")
    codewords = ()
    if "codeword" in raw:
        codewords = _choices(
            raw["codeword"], "codeword", tuple(CODEWORDS), True
        )
    if ppw and not codewords:
        raise _fail(f"arm {name}: ppw arms need a codeword")
    if tour and codewords:
        raise _fail(f"arm {name}: {sampler} arms take no codeword")
    shares = _seq(raw.get("shares", list(DEFAULT_SHARES)), "shares")
    if len(shares) != 3:
        raise _fail(f"shares must have 3 entries: {shares}")
    shares = tuple(_real(s, "shares") for s in shares)
    lengths = _ints(raw.get("lengths", []), "lengths", 1)
    comps = tuple(_seq(raw.get("compositions", []), "compositions"))
    for c in comps:
        parse_composition(c)
    _unique(list(comps), "compositions")
    if (lengths and comps) or not (lengths or comps or regime == "real"):
        raise _fail(f"arm {name}: give exactly one of lengths, compositions")
    if comps and regime != "replay":
        raise _fail("compositions are replay-only")
    writer = raw.get("writer", "O")
    if writer not in WRITERS or (comps and "writer" in raw):
        raise _fail(
            f"arm {name}: writer {writer!r} invalid or with compositions"
        )
    modes = _parse_modes(raw.get("scan", False))
    hmm = _bool(raw.get("hmm", False), "hmm")
    if not ppw and (modes != ("whole",) or hmm):
        raise _fail(f"arm {name}: scan and hmm need the ppw sampler")
    if hmm and "scan" not in modes:
        raise _fail(f"arm {name}: hmm localizes scan decisions; add scan")
    models = [_str(m, "models") for m in _seq(raw.get("models", []), "models")]
    prefixes = _choices(raw.get("prefixes", []), "prefixes", PREFIXES)
    if regime == "replay" and (models or prefixes):
        raise _fail("replay arms take no models or prefixes")
    org_mode = raw.get("org_mode", "shared")
    if org_mode not in ORG_MODES or (org_mode == "token" and not ppw):
        raise _fail(f"arm {name}: org_mode {org_mode!r} invalid here")
    rounds = None
    if "rounds" in raw:
        r = _seq(raw["rounds"], "rounds")
        if len(r) != 3:
            raise _fail(f"rounds must be [n_A, n_O, n_P]: {r}")
        rounds = tuple(_int(v, "rounds", 0) for v in r)
        try:
            TournamentConfig(*rounds)
        except (TypeError, ValueError) as err:
            raise _fail(f"arm {name}: invalid rounds {rounds}: {err}") from err
    if tour != (rounds is not None):
        raise _fail(f"arm {name}: rounds are required iff tournament/tilt")
    verifiers = _parse_verifiers(raw, name, regime, sampler, rounds)
    weightings = _choices(raw.get("weightings", []), "weightings", WEIGHTINGS)
    if weightings and not tour:
        raise _fail(f"arm {name}: weightings need a tournament sampler")
    tilts = _choices(raw.get("tilts", []), "tilts", TILTS)
    if bool(tilts) != (sampler == "tilt"):
        raise _fail(f"arm {name}: tilts are required iff the sampler is tilt")
    bank_classes = None
    if raw.get("bank_classes") is not None:
        bank_classes = _parse_classes(raw["bank_classes"], "bank_classes")
    class_banks: tuple[tuple[str, tuple[str, ...]], ...] = ()
    if raw.get("class_banks") is not None:
        cb = _mapping(raw["class_banks"], "class_banks")
        class_banks = tuple(
            (_str(k, "class_banks"), _parse_classes(v, f"class_banks.{k}"))
            for k, v in cb.items()
        )
        if not class_banks or bank_classes is not None:
            raise _fail("class_banks must be non-empty, without bank_classes")
    paired = _choices(raw.get("paired", []), "paired", AXES)
    arm = Arm(
        name=name,
        sampler=sampler,
        codewords=codewords,
        shares=shares,
        k_P=_int(raw.get("k_P", 8), "k_P", 0, 16),
        hs=_ints(raw.get("h", 2), "h", 1, scalar_ok=True),
        verifiers=verifiers,
        lengths=lengths,
        compositions=comps,
        writer=writer,
        text_types=_unique(
            [
                _str(t, "text_types")
                for t in _seq(raw.get("text_types", []), "text_types")
            ],
            "text_types",
        ),
        trials_per_cell=_int(raw.get("trials_per_cell"), "trials_per_cell", 1),
        edits=_parse_edits(raw.get("edits"), regime),
        modes=modes,
        hmm=hmm,
        models=_unique(models, "models"),
        prefixes=prefixes,
        org_mode=org_mode,
        private=_bool(raw.get("private", True), "private"),
        rounds=rounds,
        weightings=weightings,
        tilts=tilts,
        bank_classes=bank_classes,
        class_banks=class_banks,
        paired=DEFAULT_PAIRED | frozenset(paired),
    )
    _check_params(arm)
    return arm


def _parse_real(raw: Mapping[str, Any], regime: str) -> dict[str, Any]:
    present = _REAL_KEYS & set(raw)
    if present and regime != "real":
        raise _fail(f"{sorted(present)} are real-regime keys")
    out: dict[str, Any] = {}
    if raw.get("generations") is not None:
        gen = raw["generations"]
        if not isinstance(gen, str) or not _EXPERIMENT_ID.fullmatch(gen):
            raise _fail(f"generations {gen!r} is not an experiment id")
        out["generations"] = gen
    out["scopes"] = _choices(raw.get("scopes") or [], "scopes", NONCE_SCOPES)
    out["analyses"] = _choices(
        raw.get("analyses") or [], "analyses", REAL_ANALYSES
    )
    if raw.get("tournament") is not None:
        t = _mapping(raw["tournament"], "tournament")
        if set(t) != {"n_A", "n_O", "n_P"}:
            raise _fail("tournament needs exactly {n_A, n_O, n_P}")
        rounds = tuple(
            _int(t[k], f"tournament.{k}", 0) for k in ("n_A", "n_O", "n_P")
        )
        try:
            TournamentConfig(*rounds)
        except (TypeError, ValueError) as err:
            raise _fail(f"invalid tournament {rounds}: {err}") from err
        out["tournament"] = rounds
    if raw.get("openings") is not None:
        out["openings"] = _int(raw["openings"], "openings", 1)
    return out


def _parse_arms(raw: Mapping[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    base = {k: raw[k] for k in _ARM_KEYS if k in raw}
    if raw.get("arms") is None:
        return [("main", base)]
    specs, names = [], []
    for i, entry in enumerate(_seq(raw["arms"], "arms")):
        entry = _mapping(entry, f"arms[{i}]")
        name = entry.get("name")
        if not isinstance(name, str) or not _ARM_NAME.fullmatch(name):
            raise _fail(f"arms[{i}].name {name!r} must match [a-z][a-z0-9_]*")
        extra = set(entry) - _ARM_KEYS - {"name"}
        if extra:
            raise _fail(f"arms[{i}]: unknown keys {sorted(extra)}")
        names.append(name)
        override = {k: v for k, v in entry.items() if k != "name"}
        specs.append((name, {**base, **override}))
    if not specs:
        raise _fail("arms must be non-empty")
    _unique(names, "arm names")
    return specs


def parse_experiment(raw: Mapping[str, Any]) -> ExperimentConfig:
    """Validate a parsed experiment YAML into an `ExperimentConfig`.

    Args:
        raw: The YAML mapping (schema in the module docstring).

    Returns:
        The validated config.

    Raises:
        ExperimentConfigError: On an unknown key, a missing or ill-typed
            value, or an inconsistent combination.
    """
    raw = _mapping(raw, "experiment config")
    unknown = set(raw) - _TOP_KEYS - _ARM_KEYS - _REAL_KEYS
    if unknown:
        raise _fail(f"unknown keys {sorted(unknown)}")
    exp_id = raw.get("experiment")
    if not isinstance(exp_id, str) or not _EXPERIMENT_ID.fullmatch(exp_id):
        raise _fail(f"experiment id {exp_id!r} must match E<2 digits>[a-z0-9]*")
    regime = raw.get("regime")
    if regime not in REGIMES:
        raise _fail(f"regime {regime!r} not in {REGIMES}")
    arms = tuple(_parse_arm(n, a, regime) for n, a in _parse_arms(raw))
    real = _parse_real(raw, regime)
    cal = None
    if raw.get("calibration") is not None:
        c = _mapping(raw["calibration"], "calibration")
        if set(c) != {"trials", "n"}:
            raise _fail("calibration needs exactly {trials, n}")
        cal = Calibration(
            _int(c["trials"], "calibration.trials", 1),
            _int(c["n"], "calibration.n", 1),
        )
    needs_cal = any(
        a.sampler == "tilt" or "weighted" in a.weightings for a in arms
    )
    if needs_cal != (cal is not None):
        raise _fail("calibration is required iff weighted rounds or tilt")
    targets = _mapping(raw.get("tilt_targets") or {}, "tilt_targets")
    tilt_targets = tuple(
        (_str(k, "tilt_targets"), _real(v, f"tilt_targets.{k}"))
        for k, v in targets.items()
    )
    strong = raw.get("tilt_strong_factor")
    strong = None if strong is None else _real(strong, "tilt_strong_factor")
    used = {t for a in arms for t in a.tilts}
    for t in used:
        if t == "strong" and (strong is None or "default" not in targets):
            raise _fail("strong tilt needs tilt_strong_factor and default")
        if t != "strong" and t not in targets:
            raise _fail(f"tilt {t!r} has no target")
    for k, v in tilt_targets:
        if k not in ("weak", "default") or v <= 1.0:
            raise _fail(f"tilt target {k}={v}: weak/default ratios > 1")
    if strong is not None and strong <= 1.0:
        raise _fail("tilt_strong_factor must be > 1")
    blocks = {}
    for key in ("options", "generation"):
        try:
            blocks[key] = json.dumps(
                dict(_mapping(raw.get(key) or {}, key)),
                sort_keys=True,
                allow_nan=False,
            )
        except (TypeError, ValueError) as err:
            raise _fail(f"{key} must be JSON-serializable: {err}") from err
    return ExperimentConfig(
        experiment=exp_id,
        table=_str(raw.get("table"), "table"),
        regime=regime,
        arms=arms,
        N=_int(raw.get("N", DEFAULT_N), "N", 1, 2**32),
        keysets=_int(raw.get("keysets", DEFAULT_KEYSETS), "keysets", 1),
        seed=_int(raw.get("seed", 0), "seed", 0, 2**64 - 1),
        notes=str(raw.get("notes") or ""),
        calibration=cal,
        tilt_targets=tilt_targets,
        tilt_strong_factor=strong,
        options_json=blocks["options"],
        generation_json=blocks["generation"],
        **real,
    )


def to_dict(exp: ExperimentConfig) -> dict[str, Any]:
    """Return a JSON-safe dict of the config (run identity, manifests)."""
    raw = asdict(exp)
    for arm in raw["arms"]:
        arm["paired"] = sorted(arm["paired"])
    return json.loads(json.dumps(raw))


def params_for(arm: Arm, codeword: str | None, h: int) -> PPWParams:
    """Return the PPW parameters of an arm at one codeword and h.

    Args:
        arm: Arm (shares, k_P).
        codeword: '3x16', '4x12', or None for the defaults (tournament).
        h: Context width.

    Returns:
        The parameters.
    """
    kw: dict[str, Any] = {"h": h, "shares": arm.shares, "k_P": arm.k_P}
    if codeword is not None:
        kw["K"], kw["width"] = CODEWORDS[codeword]
    return PPWParams(**kw)


def _arm_axes(arm: Arm, regime: str) -> list[tuple[str, list[Any]]]:
    tour = arm.rounds is not None
    pts: list[dict[str, Any]]
    if arm.compositions:
        pts = [
            {"composition": c, "n": composition_length(c)}
            for c in arm.compositions
        ]
    elif regime == "replay":
        pts = [{"composition": f"{arm.writer}{n}", "n": n} for n in arm.lengths]
    else:
        pts = [{"n": n} for n in arm.lengths]
    axes: dict[str, list[Any]] = {
        "arm": [arm.name],
        "bank_class": [k for k, _ in arm.class_banks],
        "model": list(arm.models),
        "codeword": list(arm.codewords),
        "h": list(arm.hs),
        "rounds": ["/".join(map(str, arm.rounds))] if tour else [],
        "tilt": list(arm.tilts),
        "composition": pts,
        "edit_rate": list(arm.edits.rates) if arm.edits else [],
        "verifier": list(arm.verifiers),
        "weighting": list(arm.weightings),
        "mode": list(arm.modes) if arm.sampler == "ppw" else [],
        "prefix": list(arm.prefixes),
        "org_mode": [arm.org_mode] if arm.sampler == "ppw" else [],
    }
    return [(a, axes[a]) for a in AXES if a != "n" and axes[a]]


def cells(exp: ExperimentConfig) -> tuple[Cell, ...]:
    """Enumerate the decision cells of every arm (grid order, `AXES`).

    Args:
        exp: Experiment config.

    Returns:
        Cells, arm by arm; an arm's cells are the Cartesian product of its
        axes, with `composition` and `n` moving together.
    """
    out = []
    for arm in exp.arms:
        axes = _arm_axes(arm, exp.regime)
        for combo in itertools.product(*(vals for _, vals in axes)):
            items: list[tuple[str, Any]] = []
            for (axis, _), value in zip(axes, combo, strict=True):
                if axis == "composition":
                    items += sorted(
                        value.items(), key=lambda kv: AXES.index(kv[0])
                    )
                else:
                    items.append((axis, value))
            items.sort(key=lambda kv: AXES.index(kv[0]))
            out.append(Cell(arm.name, tuple(items), arm.paired))
    return tuple(out)


def generation_units(exp: ExperimentConfig) -> tuple[GenerationUnit, ...]:
    """Group the decision cells by generation key (first-appearance order).

    Args:
        exp: Experiment config.

    Returns:
        Units; each trial draws one text per unit.
    """
    groups: dict[tuple[str, tuple[tuple[str, Any], ...]], list[Cell]] = {}
    for c in cells(exp):
        key = (c.arm, tuple((k, v) for k, v in c.items if k not in c.paired))
        groups.setdefault(key, []).append(c)
    return tuple(
        GenerationUnit(arm, gen, tuple(cs)) for (arm, gen), cs in groups.items()
    )


def shard_range(n_trials: int, shard: int, num_shards: int) -> range:
    """Return shard s's trial indices `[n s // k, n (s + 1) // k)`.

    Args:
        n_trials: Trials of the cell.
        shard: Shard index in [0, num_shards).
        num_shards: Number of shards (>= 1).

    Returns:
        The contiguous trial range; ranges of all shards partition
        `range(n_trials)`.
    """
    n = _int(n_trials, "n_trials", 0)
    k = _int(num_shards, "num_shards", 1)
    s = _int(shard, "shard", 0, k - 1)
    return range(n * s // k, n * (s + 1) // k)


def keyset_of(trial: int, keysets: int) -> int:
    """Return the key set of a trial, `trial mod keysets` (§4.2)."""
    return _int(trial, "trial", 0) % _int(keysets, "keysets", 1)


def trial_seed(
    run_set_id: str, experiment: str, cell: Mapping[str, Any], trial: int
) -> int:
    """Return a trial's 64-bit seed: BLAKE2b over canonical JSON.

    The message is `json.dumps([run_set_id, experiment, cell, trial])`
    with sorted keys and no whitespace; the digest is 8 bytes with
    personalization `ppw1.trial`, read little-endian. [novel encoding]

    Args:
        run_set_id: Run-set id.
        experiment: Experiment id.
        cell: Generation key (or any JSON-able factor mapping).
        trial: Trial index (>= 0).

    Returns:
        The seed in [0, 2^64).
    """
    msg = json.dumps(
        [run_set_id, experiment, dict(cell), _int(trial, "trial", 0)],
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
    digest = hashlib.blake2b(
        msg.encode(), digest_size=8, person=_SEED_PERSON
    ).digest()
    return int.from_bytes(digest, "little")


def trial_rng(
    run_set_id: str, experiment: str, cell: Mapping[str, Any], trial: int
) -> np.random.Generator:
    """Return `Generator(PCG64(trial_seed(...)))` for a trial."""
    seed = trial_seed(run_set_id, experiment, cell, trial)
    return np.random.Generator(np.random.PCG64(seed))


def master_secret(seed: int) -> bytes:
    """Return the 32-byte key master `BLAKE2b(u64le(seed), 'ppw1.master')`."""
    s = _int(seed, "seed", 0, 2**64 - 1)
    return hashlib.blake2b(
        s.to_bytes(8, "little"), digest_size=32, person=_MASTER_PERSON
    ).digest()
