"""PPW replication target table, qualitative claims, null criteria, verdict.

Implements the acceptance rules of the workspace notes
`20261006_ppw_experiments.md` §12 over per-trial records (mappings with
the shared record schema: experiment, regime, cell, trial, keyset,
ai_logp, ai_detect, org_logp, org_detect, priv_status, priv_correct,
misattribution, log_B_FA, ...). Pure: the IO layer loads the records and
resolves `metrics` sources (values read from stage metrics files) into a
lookup table.

- §12.1 per-target consistency. Rates: `evalstats.replication_consistent`
  (Newcombe hybrid-score CI of ours - reported at the rounding endpoint
  closest to ours; Clopper-Pearson at reported 0 or 1). Means: the
  reported value (or range) intersects our CI widened by 5% relative.
  Ratios (oracle PPL): our CI overlaps the target band, or lies above a
  bound. Counts: zero for null criteria, else the reported rate lies in
  our Clopper-Pearson CI.
- §12.2 claims Q1-Q15: conditions between measures (rates, means, AUCs,
  per-group maxima, metric values, counts).
- §12.3 null criteria: exact one-sided binomial tail tests with Holm,
  zero misattributions with the `1 - 0.05^(1/n)` bound, zero private
  authentications on human and cross-key text, no invalid outputs, the
  brute-force audit agreeing with the threshold algorithm.
- §12.4 verdict: validated / partially validated / not validated, or
  incomplete while any target, claim or criterion lacks data.

Comparison operators [novel operationalization of §12.2's wording], on
d = left - right with its 95% CI [lo, hi]: `lt`/`gt` the point direction;
`ll`/`gg` (much less/greater) the CI excludes 0 in that direction;
`le`/`ge` not significantly violated (lo <= 0 / hi >= 0); `approx` the CI
contains 0 (a rate against a constant: its Clopper-Pearson CI meets the
constant's 2-decimal rounding interval); `eq` exact equality of points;
`zero` a count of 0. The CI of d is a paired bootstrap when both sides
hold one value per common unit (trial), else Newcombe for two rates, else
the interval difference [lo_L - hi_R, hi_L - lo_R] (CI overlap).
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from senior_design_ai_safety.evalstats import (
    Estimate,
    bootstrap_ci,
    clopper_pearson_ci,
    cp_upper_bound,
    holm_adjust,
    log_p_binom_upper,
    newcombe_diff_ci,
    paired_bootstrap_diff_ci,
    replication_consistent,
    wilson_ci,
)

KINDS = ("rate", "mean", "ratio", "count")
ROLES = ("target", "restatement", "null", "info")
MEASURE_KINDS = ("rate", "mean", "count", "auc", "max_rate", "metrics", "max")
OPS = ("lt", "gt", "le", "ge", "ll", "gg", "approx", "eq", "zero")
STATUSES = ("consistent", "inconsistent", "missing", "info", "restatement")
VERDICTS = ("validated", "partially validated", "not validated", "incomplete")
LAYER_FIELDS = {"ai": "ai_logp", "org": "org_logp", "priv": "log_B_FA"}
SELF = "self"
_EQ_TOL = 1e-12
_MISSING = object()


class TargetSpecError(ValueError):
    """The target table, a claim or the null spec is malformed."""


@dataclass(frozen=True)
class Measure:
    """What to measure on the per-trial records (or a metrics value).

    Attributes:
        kind: rate (mean of a boolean, Wilson CI), mean (bootstrap CI),
            count (sum), auc (positives vs `neg`), max_rate (largest
            per-group rate, no CI), metrics (a value read from a stage's
            metrics, `source`), max (the larger of `of`).
        experiments: Experiments whose records are selected.
        cell: Factor values a record must have (looked up in its `cell`
            mapping first, then at top level).
        metric: Record field (or derived: priv_auth, priv_likely, one,
            scored_fraction).
        threshold: For log-p fields, the event is `metric <= log(t)`.
        weight: Field weighting each trial's value (pooled means).
        clusters: Field whose values are resampled jointly (bootstrap).
        unique: Keep one record per trial.
        group_by: Grouping field of max_rate.
        neg: Negatives of an auc (same metric).
        source: (run_set, stage, cell, key) of a metrics value.
        of: Candidates of a max.
    """

    kind: str
    experiments: tuple[str, ...] = ()
    cell: Mapping[str, Any] = field(default_factory=dict)
    metric: str | None = None
    threshold: float | None = None
    weight: str | None = None
    clusters: str | None = None
    unique: bool = False
    group_by: str | None = None
    neg: Measure | None = None
    source: tuple[str, str, str, str] | None = None
    of: tuple[Measure, ...] = ()


@dataclass(frozen=True)
class Target:
    """One reported number of the draft (experiments notes §7).

    Attributes:
        id: Unique id (`T1.text.ai.50`).
        target: Row of the §7 table (T1..T78).
        table: LaTeX table label or `text:<topic>` for in-text numbers.
        row: Row label in the paper-style table.
        col: Column label in the paper-style table.
        tex: Draft line(s).
        kind: rate, mean, ratio or count.
        role: target (counts toward §12.1), restatement (duplicates
            `restates`), null (a §12.3 zero), info (reported only).
        value: Reported value, a (lo, hi) range, or None.
        n_paper: The draft's sample size (§12.1; 70 when unknown).
        decimals: Decimal places of the reported value.
        measure: How ours is computed; None for pure info rows.
        band: Ratio targets: our CI must overlap this band.
        above: Ratio targets: our CI must lie above this bound.
        restates: Id of the target this one repeats.
        note: Free-text provenance.
    """

    id: str
    target: str
    table: str
    row: str
    col: str
    tex: str
    kind: str
    role: str
    value: float | tuple[float, float] | None
    n_paper: int | None
    decimals: int
    measure: Measure | None
    band: tuple[float, float] | None = None
    above: float | None = None
    restates: str | None = None
    note: str = ""


@dataclass(frozen=True)
class Condition:
    """One comparison of a claim: `left op right`.

    Attributes:
        op: One of `OPS`.
        left: Left measure.
        right: Right measure, a constant, or None (`zero`).
        label: Short description.
    """

    op: str
    left: Measure
    right: Measure | float | None
    label: str = ""


@dataclass(frozen=True)
class Claim:
    """A pre-registered qualitative claim (§12.2); all conditions must hold.

    Attributes:
        id: Q1..Q15.
        text: The claim as pre-registered.
        tex: Draft lines.
        conditions: Comparisons that operationalize it.
    """

    id: str
    text: str
    tex: str
    conditions: tuple[Condition, ...]


@dataclass(frozen=True)
class Acceptance:
    """Verdict thresholds and statistics settings (§12.1, §12.4).

    Attributes:
        validated: Consistent fraction needed for "validated".
        partial: Consistent fraction needed for "partially validated".
        mean_rel_tol: Relative widening of mean CIs.
        alpha: 1 - confidence level of every interval.
        n_boot: Bootstrap replicates.
        seed: Bootstrap seed.
    """

    validated: float = 0.90
    partial: float = 0.75
    mean_rel_tol: float = 0.05
    alpha: float = 0.05
    n_boot: int = 2000
    seed: int = 0


@dataclass(frozen=True)
class TargetTable:
    """The parsed `configs/ppw/targets.yaml`.

    Attributes:
        targets: Targets in file order.
        claims: Claims Q1-Q15.
        acceptance: Thresholds.
    """

    targets: tuple[Target, ...]
    claims: tuple[Claim, ...]
    acceptance: Acceptance

    def sources(self) -> set[tuple[str, str, str, str]]:
        """Return every metrics source the targets and claims read."""
        out: set[tuple[str, str, str, str]] = set()

        def walk(m: Measure | float | None) -> None:
            if not isinstance(m, Measure):
                return
            if m.source is not None:
                out.add(m.source)
            for sub in (m.neg, *m.of):
                walk(sub)

        for t in self.targets:
            walk(t.measure)
        for c in self.claims:
            for cond in c.conditions:
                walk(cond.left)
                walk(cond.right)
        return out


@dataclass(frozen=True)
class NullSpec:
    """Null and calibration criteria (§12.3; `configs/ppw/experiments/E15`).

    Attributes:
        alphas: Study (experiment) -> nominal levels tested.
        layers: Layer label -> log-p record field.
        holm_alpha: Holm family-wise level of the tail tests.
        tally_experiments: Replay experiments of the misattribution tally.
        cross_key_experiments: Experiments of cross-key outputs that must
            never authenticate under the recipient's key.
        draft_tally_n: The draft's replay decode count (20,592).
        audit_min: Brute-force audited passages needed per audited study.
        audited_studies: Studies that must carry audits.
    """

    alphas: Mapping[str, tuple[float, ...]]
    layers: Mapping[str, str]
    holm_alpha: float
    tally_experiments: tuple[str, ...]
    cross_key_experiments: tuple[str, ...]
    draft_tally_n: int
    audit_min: int
    audited_studies: tuple[str, ...]


@dataclass(frozen=True)
class Value:
    """A measured value.

    Attributes:
        est: Point estimate with CI; None when missing.
        n: Units (trials, groups) behind it.
        k: Successes (rates) or the sum (counts).
        units: Per-unit values keyed by trial (rates and unweighted
            means), for paired comparisons.
        reason: Why the value is missing.
    """

    est: Estimate | None
    n: int = 0
    k: int | None = None
    units: Mapping[str, float] | None = None
    reason: str = ""

    @property
    def missing(self) -> bool:
        """Whether no value could be computed."""
        return self.est is None


@dataclass(frozen=True)
class TargetResult:
    """Our value for one target and its §12.1 verdict.

    Attributes:
        target: The target.
        status: One of `STATUSES`.
        ours: Our value.
        method: Consistency rule applied.
        interval: Interval the rule was decided on.
        direction: Sign of ours - reported (0 if inside or unknown).
        detail: Human-readable explanation.
    """

    target: Target
    status: str
    ours: Value
    method: str = ""
    interval: Estimate | None = None
    direction: int = 0
    detail: str = ""


@dataclass(frozen=True)
class ConditionResult:
    """Evaluation of one claim condition.

    Attributes:
        condition: The condition.
        holds: True, False, or None when data are missing.
        left: Left value.
        right: Right value (None for a constant or `zero`).
        diff: CI of left - right (None for `zero`/`eq` without CIs).
        method: How the difference CI was formed.
    """

    condition: Condition
    holds: bool | None
    left: Value
    right: Value | None
    diff: Estimate | None
    method: str


@dataclass(frozen=True)
class ClaimResult:
    """Evaluation of one claim.

    Attributes:
        claim: The claim.
        holds: All conditions hold; None if any lacks data.
        conditions: Per-condition results.
    """

    claim: Claim
    holds: bool | None
    conditions: tuple[ConditionResult, ...]


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------


def _req(raw: Mapping[str, Any], key: str, what: str) -> Any:
    if key not in raw:
        raise TargetSpecError(f"{what}: missing {key!r}")
    return raw[key]


def _experiments(value: Any) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, str):
        return (value,)
    return tuple(str(v) for v in value)


def parse_measure(raw: Mapping[str, Any], default_kind: str) -> Measure:
    """Parse a measure mapping (target fields or a claim side).

    Args:
        raw: Mapping with `source`, `max`, or selector fields
            (`experiment`, `cell`, `metric`, `threshold`, `weight`,
            `clusters`, `unique`, `group_by`, `neg`, `kind`).
        default_kind: Kind when `raw` has no `kind`.

    Returns:
        The measure.

    Raises:
        TargetSpecError: On an unknown kind or missing selector fields.
    """
    if "source" in raw:
        src = raw["source"]
        try:
            source = (
                str(src.get("run_set", SELF)),
                str(src["stage"]),
                str(src["cell"]),
                str(src["key"]),
            )
        except (AttributeError, KeyError) as err:
            raise TargetSpecError(f"bad source {src!r}") from err
        return Measure(kind="metrics", source=source)
    if "max" in raw:
        of = tuple(parse_measure(m, default_kind) for m in raw["max"])
        if len(of) < 2:
            raise TargetSpecError("max needs at least two measures")
        return Measure(kind="max", of=of)
    kind = str(raw.get("kind", default_kind))
    if "neg" in raw:
        kind = "auc"
    elif "group_by" in raw:
        kind = "max_rate"
    if kind not in MEASURE_KINDS:
        raise TargetSpecError(f"unknown measure kind {kind!r}")
    exps = _experiments(raw.get("experiment"))
    metric = raw.get("metric")
    if not exps or not metric:
        raise TargetSpecError(f"measure {dict(raw)!r} needs experiment, metric")
    neg = None
    if kind == "auc":
        neg_raw = dict(raw["neg"])
        neg_raw.setdefault("experiment", list(exps))
        neg_raw.setdefault("metric", metric)
        neg = parse_measure({**neg_raw, "kind": "mean"}, "mean")
    thr = raw.get("threshold")
    if thr is not None and not 0.0 < float(thr) <= 1.0:
        raise TargetSpecError(f"threshold {thr} must be in (0, 1]")
    return Measure(
        kind=kind,
        experiments=exps,
        cell=dict(raw.get("cell") or {}),
        metric=str(metric),
        threshold=None if thr is None else float(thr),
        weight=raw.get("weight"),
        clusters=raw.get("clusters"),
        unique=bool(raw.get("unique", False)),
        group_by=raw.get("group_by"),
        neg=neg,
    )


_MEASURE_KEYS = (
    "source",
    "experiment",
    "cell",
    "metric",
    "threshold",
    "weight",
    "clusters",
    "unique",
    "group_by",
    "neg",
    "max",
)
_DEFAULT_MEASURE = {"rate": "rate", "mean": "mean", "count": "count"}


def _value(raw: Any, what: str) -> float | tuple[float, float] | None:
    if raw is None:
        return None
    if isinstance(raw, (list, tuple)):
        if len(raw) != 2 or float(raw[0]) > float(raw[1]):
            raise TargetSpecError(f"{what}: range must be [lo, hi]")
        return (float(raw[0]), float(raw[1]))
    return float(raw)


def parse_target(raw: Mapping[str, Any], defaults: Mapping[str, Any]) -> Target:
    """Parse one target entry (defaults: `decimals`, `role`).

    Raises:
        TargetSpecError: On missing or inconsistent fields.
    """
    raw = {**defaults, **raw}
    tid = str(_req(raw, "id", "target"))
    kind = str(_req(raw, "kind", tid))
    role = str(raw.get("role", "target"))
    if kind not in KINDS or role not in ROLES:
        raise TargetSpecError(f"{tid}: kind {kind!r} / role {role!r}")
    measure = None
    if any(k in raw for k in _MEASURE_KEYS):
        sub = {k: raw[k] for k in _MEASURE_KEYS if k in raw}
        measure = parse_measure(sub, _DEFAULT_MEASURE.get(kind, "mean"))
    elif role not in ("info", "restatement"):
        raise TargetSpecError(f"{tid}: {role} rows need a measure")
    value = _value(raw.get("value"), tid)
    n_paper = raw.get("n_paper")
    decimals = int(raw.get("decimals", 2))
    band = raw.get("band")
    above = raw.get("above")
    t = Target(
        id=tid,
        target=str(_req(raw, "target", tid)),
        table=str(_req(raw, "table", tid)),
        row=str(raw.get("row", tid)),
        col=str(raw.get("col", "")),
        tex=str(_req(raw, "tex", tid)),
        kind=kind,
        role=role,
        value=value,
        n_paper=None if n_paper is None else int(n_paper),
        decimals=decimals,
        measure=measure,
        band=None if band is None else (float(band[0]), float(band[1])),
        above=None if above is None else float(above),
        restates=raw.get("restates"),
        note=str(raw.get("note", "")),
    )
    _check_target(t)
    return t


def _check_target(t: Target) -> None:
    if t.role in ("target", "restatement") and t.value is None:
        raise TargetSpecError(f"{t.id}: needs a reported value")
    if t.role == "restatement" and not t.restates:
        raise TargetSpecError(f"{t.id}: restatement without `restates`")
    if t.role == "info":
        return
    if t.role == "null" and t.kind != "count":
        raise TargetSpecError(f"{t.id}: null rows are counts")
    if t.role == "restatement":
        return
    if t.kind in ("rate", "count") and t.measure.kind != t.kind:
        raise TargetSpecError(f"{t.id}: {t.kind} needs a {t.kind} measure")
    if t.kind == "rate":
        if not isinstance(t.value, float) or not 0.0 <= t.value <= 1.0:
            raise TargetSpecError(f"{t.id}: rate value must be in [0, 1]")
        steps = t.value * 10**t.decimals
        if abs(steps - round(steps)) > 1e-6:
            raise TargetSpecError(f"{t.id}: {t.value} not on the grid")
        if t.n_paper is None or t.n_paper < 1:
            raise TargetSpecError(f"{t.id}: rate targets need n_paper >= 1")
    if t.kind == "ratio" and t.role == "target":
        if (t.band is None) == (t.above is None):
            raise TargetSpecError(f"{t.id}: ratio needs band xor above")
    if t.kind == "count" and t.role == "target" and not t.n_paper:
        raise TargetSpecError(f"{t.id}: count targets need n_paper")


def _parse_side(raw: Any) -> Measure | float | None:
    if raw is None:
        return None
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        return float(raw)
    return parse_measure(raw, "rate")


def parse_claim(raw: Mapping[str, Any]) -> Claim:
    """Parse one claim with its conditions.

    Raises:
        TargetSpecError: On an unknown op or a malformed side.
    """
    cid = str(_req(raw, "id", "claim"))
    conds = []
    for c in _req(raw, "conditions", cid):
        op = str(_req(c, "op", cid))
        if op not in OPS:
            raise TargetSpecError(f"{cid}: unknown op {op!r}")
        left = _parse_side(_req(c, "left", cid))
        right = _parse_side(c.get("right"))
        if not isinstance(left, Measure):
            raise TargetSpecError(f"{cid}: left must be a measure")
        if (op == "zero") != (right is None):
            raise TargetSpecError(f"{cid}: `zero` (only) takes no right side")
        conds.append(Condition(op, left, right, str(c.get("label", ""))))
    if not conds:
        raise TargetSpecError(f"{cid}: no conditions")
    return Claim(
        cid, str(raw.get("text", "")), str(raw.get("tex", "")), tuple(conds)
    )


def parse_target_table(raw: Mapping[str, Any]) -> TargetTable:
    """Parse and validate the loaded `targets.yaml` mapping.

    Raises:
        TargetSpecError: Duplicate ids, a restatement of an unknown target
            or of a different value, or any malformed entry.
    """
    defaults = dict(raw.get("defaults") or {})
    targets = tuple(
        parse_target(t, defaults) for t in _req(raw, "targets", "table")
    )
    ids = [t.id for t in targets]
    dup = sorted({i for i in ids if ids.count(i) > 1})
    if dup:
        raise TargetSpecError(f"duplicate target ids {dup}")
    by_id = {t.id: t for t in targets}
    for t in targets:
        if t.restates is not None:
            ref = by_id.get(t.restates)
            if ref is None or ref.value != t.value:
                raise TargetSpecError(
                    f"{t.id} restates {t.restates!r} with another value"
                )
    claims = tuple(parse_claim(c) for c in raw.get("claims") or ())
    cids = [c.id for c in claims]
    if len(set(cids)) != len(cids):
        raise TargetSpecError("duplicate claim ids")
    acc = Acceptance(**dict(raw.get("acceptance") or {}))
    if not 0 < acc.partial <= acc.validated <= 1:
        raise TargetSpecError("need 0 < partial <= validated <= 1")
    return TargetTable(targets, claims, acc)


def parse_null_spec(raw: Mapping[str, Any]) -> NullSpec:
    """Parse the null criteria block of the E15 experiment config.

    Raises:
        TargetSpecError: On missing fields or levels outside (0, 1).
    """
    crit = _req(raw, "null_criteria", "E15")
    alphas = {
        str(s): tuple(float(a) for a in v)
        for s, v in _req(crit, "alphas", "null_criteria").items()
    }
    for s, levels in alphas.items():
        if not levels or not all(0.0 < a < 1.0 for a in levels):
            raise TargetSpecError(f"{s}: alphas must be in (0, 1)")
    layers = dict(crit.get("layers") or LAYER_FIELDS)
    holm = float(_req(crit, "holm_alpha", "null_criteria"))
    if not 0.0 < holm < 1.0:
        raise TargetSpecError("holm_alpha must be in (0, 1)")
    return NullSpec(
        alphas=alphas,
        layers=layers,
        holm_alpha=holm,
        tally_experiments=_experiments(crit.get("tally_experiments")),
        cross_key_experiments=_experiments(crit.get("cross_key_experiments")),
        draft_tally_n=int(crit.get("draft_tally_n", 0)),
        audit_min=int(crit.get("audit_min", 0)),
        audited_studies=_experiments(crit.get("audited_studies")),
    )


# ---------------------------------------------------------------------------
# Records and measures
# ---------------------------------------------------------------------------

Records = Mapping[str, Sequence[Mapping[str, Any]]]
Lookup = Mapping[tuple[str, str, str, str], Estimate]


def index_records(records: Sequence[Mapping[str, Any]]) -> dict[str, list]:
    """Group records by their `experiment` field (file order kept)."""
    out: dict[str, list] = defaultdict(list)
    for r in records:
        out[str(r.get("experiment"))].append(r)
    return dict(out)


def _scored(rec: Mapping[str, Any]) -> int | None:
    scored = rec.get("scored")
    if scored:
        return sum(v for v in scored.values() if v is not None)
    parts = [rec.get(f"scored_{c}") for c in "AOP"]
    return None if None in parts else sum(parts)


def _ratio(num: Any, den: Any) -> float | None:
    return None if num is None or not den else float(num) / float(den)


def metric_value(rec: Mapping[str, Any], metric: str) -> Any:
    """Return a record field or a derived metric (None when absent).

    Derived: `priv_auth` / `priv_likely` (status, any case), `one`
    (always 1), `scored_fraction` (scored slots over observed tokens,
    from `scored` or `scored_A/O/P`), `match_win_rate` /
    `match_null_rate` (`mw_wins` / `mw_null_sum` over `mw_slots`).
    """
    if metric in ("priv_auth", "priv_likely"):
        status = rec.get("priv_status")
        want = "authenticated" if metric == "priv_auth" else "likely"
        return None if status is None else str(status).lower() == want
    if metric == "one":
        return 1
    if metric == "scored_fraction":
        return _ratio(_scored(rec), rec.get("n_observed"))
    if metric == "match_win_rate":
        return _ratio(rec.get("mw_wins"), rec.get("mw_slots"))
    if metric == "match_null_rate":
        return _ratio(rec.get("mw_null_sum"), rec.get("mw_slots"))
    return rec.get(metric)


def _same(a: Any, b: Any) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return bool(a) == bool(b) and type(a) is type(b)
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(float(a) - float(b)) <= 1e-9
    return str(a) == str(b)


def matches(rec: Mapping[str, Any], cell: Mapping[str, Any]) -> bool:
    """Whether a record has every factor value of `cell`.

    A factor is looked up in the record's `cell` mapping, then at top
    level; a missing or None factor never matches; a list matches any of
    its values.
    """
    rc = rec.get("cell") or {}
    for key, want in cell.items():
        got = rc[key] if key in rc else rec.get(key, _MISSING)
        if got is _MISSING or got is None:
            return False
        options = want if isinstance(want, (list, tuple)) else (want,)
        if not any(_same(got, w) for w in options):
            return False
    return True


def _unit(rec: Mapping[str, Any]) -> str:
    return str(rec.get("trial"))


def select(data: Records, m: Measure) -> list[Mapping[str, Any]]:
    """Return the records of `m`'s experiments matching its cell."""
    rows = [
        r for e in m.experiments for r in data.get(e, ()) if matches(r, m.cell)
    ]
    if m.unique:
        seen: set[str] = set()
        kept = []
        for r in rows:
            u = _unit(r)
            if u not in seen:
                seen.add(u)
                kept.append(r)
        rows = kept
    return rows


def _event(v: Any, threshold: float | None) -> float | None:
    if v is None:
        return None
    if threshold is None:
        return float(v)
    x = float(v)
    return None if math.isnan(x) else float(x <= math.log(threshold))


def _units(rows: Sequence[Mapping[str, Any]], vals: Sequence[float]) -> Any:
    keys = [_unit(r) for r in rows]
    if len(set(keys)) != len(keys):
        return None
    return dict(zip(keys, vals, strict=True))


def _point(x: float) -> Estimate:
    return Estimate(x, x, x)


def _auc_stat(values: np.ndarray, weights: np.ndarray) -> np.ndarray:
    pos, neg = values[:, 0], values[:, 1]
    cmp = (pos[:, None] > neg[None, :]) + 0.5 * (pos[:, None] == neg[None, :])
    w = np.asarray(weights, dtype=np.float64)
    return ((w @ cmp) * w).sum(axis=1) / w.sum(axis=1) ** 2


def evaluate(
    m: Measure, data: Records, lookup: Lookup, acc: Acceptance
) -> Value:
    """Evaluate a measure on the records (or the metrics lookup).

    Args:
        m: The measure.
        data: Records by experiment (`index_records`).
        lookup: Resolved metrics sources.
        acc: Interval and bootstrap settings.

    Returns:
        The value; missing when nothing matched.
    """
    if m.kind == "metrics":
        est = lookup.get(m.source)
        if est is None:
            return Value(None, reason=f"no metrics value {m.source}")
        return Value(est, n=1)
    if m.kind == "max":
        vals = [evaluate(x, data, lookup, acc) for x in m.of]
        if any(v.missing for v in vals):
            return Value(None, reason="a candidate of max is missing")
        return max(vals, key=lambda v: v.est.value)
    rows = select(data, m)
    if m.kind == "auc":
        return _evaluate_auc(m, rows, select(data, m.neg), acc)
    if m.kind == "max_rate":
        groups: dict[str, list[float]] = defaultdict(list)
        for r in rows:
            v = _event(metric_value(r, m.metric), m.threshold)
            g = metric_value(r, m.group_by) if m.group_by else None
            if g is None:
                g = (r.get("cell") or {}).get(m.group_by)
            if v is not None and g is not None:
                groups[str(g)].append(v)
        if not groups:
            return Value(None, reason="no records")
        best = max(float(np.mean(v)) for v in groups.values())
        return Value(_point(best), n=len(groups))
    pairs = [(r, _event(metric_value(r, m.metric), m.threshold)) for r in rows]
    pairs = [(r, v) for r, v in pairs if v is not None]
    if not pairs:
        return Value(None, reason=f"no records for {m.experiments} {m.cell}")
    kept = [r for r, _ in pairs]
    vals = [v for _, v in pairs]
    if m.kind == "count":
        k = int(round(sum(vals)))
        return Value(_point(float(k)), n=len(vals), k=k)
    if m.kind == "rate":
        if any(v not in (0.0, 1.0) for v in vals):
            raise TargetSpecError(f"{m.metric} is not boolean")
        k = int(sum(vals))
        est = wilson_ci(k, len(vals), acc.alpha)
        return Value(est, n=len(vals), k=k, units=_units(kept, vals))
    return _evaluate_mean(m, kept, vals, acc)


def _evaluate_mean(
    m: Measure,
    rows: Sequence[Mapping[str, Any]],
    vals: Sequence[float],
    acc: Acceptance,
) -> Value:
    x = np.asarray(vals, dtype=np.float64)
    if not np.isfinite(x).all():
        return Value(None, n=x.size, reason=f"non-finite {m.metric}")
    if m.weight is not None:
        w = np.asarray([float(metric_value(r, m.weight) or 0.0) for r in rows])
        if w.sum() <= 0:
            return Value(None, n=x.size, reason="zero total weight")
        point = float((w * x).sum() / w.sum())
        if x.size < 2:
            return Value(_point(point), n=x.size)
        est = bootstrap_ci(
            np.column_stack([x, w]),
            lambda v, b: (b * v[:, 0] * v[:, 1]).sum(1) / (b * v[:, 1]).sum(1),
            clusters=_cluster_labels(rows, m.clusters),
            n_boot=acc.n_boot,
            alpha=acc.alpha,
            seed=acc.seed,
        )
        return Value(est, n=x.size)
    labels = _cluster_labels(rows, m.clusters)
    if x.size < 2 or (labels is not None and len(set(labels)) < 2):
        return Value(_point(float(x.mean())), n=x.size, units=_units(rows, x))
    est = bootstrap_ci(
        x, clusters=labels, n_boot=acc.n_boot, alpha=acc.alpha, seed=acc.seed
    )
    return Value(est, n=x.size, units=_units(rows, list(x)))


def _cluster_labels(
    rows: Sequence[Mapping[str, Any]], key: str | None
) -> list[str] | None:
    if key is None:
        return None
    return [str(metric_value(r, key)) for r in rows]


def _evaluate_auc(
    m: Measure,
    pos_rows: Sequence[Mapping[str, Any]],
    neg_rows: Sequence[Mapping[str, Any]],
    acc: Acceptance,
) -> Value:
    def scores(rows: Sequence[Mapping[str, Any]]) -> dict[str, float]:
        out = {}
        for r in rows:
            v = metric_value(r, m.metric)
            if v is not None:
                out[_unit(r)] = float(v)
        return out

    pos, neg = scores(pos_rows), scores(neg_rows)
    if not pos or not neg:
        return Value(None, reason="auc needs positives and negatives")
    p = np.array(list(pos.values()))
    q = np.array(list(neg.values()))
    cmp = (p[:, None] > q[None, :]) + 0.5 * (p[:, None] == q[None, :])
    point = float(cmp.mean())
    common = sorted(set(pos) & set(neg))
    if set(pos) != set(neg) or len(common) < 2:
        return Value(_point(point), n=len(pos), reason="")
    vals = np.array([[pos[u], neg[u]] for u in common])
    est = bootstrap_ci(
        vals, _auc_stat, n_boot=acc.n_boot, alpha=acc.alpha, seed=acc.seed
    )
    return Value(Estimate(point, est.lo, est.hi), n=len(common))


# ---------------------------------------------------------------------------
# §12.1 targets
# ---------------------------------------------------------------------------


def _widen(est: Estimate, tol: float) -> tuple[float, float]:
    return est.lo - tol * abs(est.lo), est.hi + tol * abs(est.hi)


def _overlap(a: tuple[float, float], b: tuple[float, float]) -> bool:
    return a[0] <= b[1] and b[0] <= a[1]


def _range(v: float | tuple[float, float]) -> tuple[float, float]:
    return v if isinstance(v, tuple) else (v, v)


def _sign(x: float) -> int:
    return (x > 0) - (x < 0)


def check_target(t: Target, ours: Value, acc: Acceptance) -> TargetResult:
    """Decide one target's §12.1 status from our value.

    Args:
        t: The target.
        ours: Our value (from `evaluate`).
        acc: Thresholds.

    Returns:
        The result; consistent/inconsistent only for role target and
        null rows, info and restatement rows are reported as such.
    """
    if t.role == "info":
        return TargetResult(t, "info", ours)
    if t.role == "restatement":
        return TargetResult(t, "restatement", ours, detail=f"= {t.restates}")
    if ours.missing:
        return TargetResult(t, "missing", ours, detail=ours.reason)
    est = ours.est
    if t.kind == "count":
        if t.role == "null":
            ok = ours.k == 0
            return TargetResult(
                t,
                "consistent" if ok else "inconsistent",
                ours,
                "zero",
                _point(float(ours.k)),
                _sign(ours.k),
                f"{ours.k} of {ours.n}",
            )
        ci = clopper_pearson_ci(ours.k, ours.n, acc.alpha)
        rep = float(t.value) / t.n_paper
        ok = ci.contains(rep)
        return TargetResult(
            t,
            "consistent" if ok else "inconsistent",
            ours,
            "clopper_pearson_count",
            ci,
            0 if ok else _sign(ci.value - rep),
            f"{ours.k}/{ours.n} vs {t.value}/{t.n_paper}",
        )
    if t.kind == "rate":
        c = replication_consistent(
            ours.k, ours.n, float(t.value), t.n_paper, acc.alpha, t.decimals
        )
        return TargetResult(
            t,
            "consistent" if c.consistent else "inconsistent",
            ours,
            c.method,
            c.interval,
            0 if c.consistent else _sign(c.p_ours - c.p_paper),
            f"{ours.k}/{ours.n} vs {t.value} (n_paper {t.n_paper})",
        )
    if t.kind == "mean":
        lo, hi = _widen(est, acc.mean_rel_tol)
        rep = _range(t.value)
        ok = _overlap((lo, hi), rep)
        direction = 0 if ok else _sign(est.value - rep[0])
        return TargetResult(
            t,
            "consistent" if ok else "inconsistent",
            ours,
            "widened_ci",
            Estimate(est.value, lo, hi),
            direction,
        )
    if t.band is not None:
        ok = _overlap((est.lo, est.hi), t.band)
        direction = 0 if ok else _sign(est.value - t.band[0])
        return TargetResult(
            t,
            "consistent" if ok else "inconsistent",
            ours,
            "band",
            est,
            direction,
        )
    ok = est.lo > t.above
    return TargetResult(
        t,
        "consistent" if ok else "inconsistent",
        ours,
        "above",
        est,
        0 if ok else -1,
    )


def evaluate_targets(
    table: TargetTable, data: Records, lookup: Lookup
) -> list[TargetResult]:
    """Evaluate every target of the table."""
    out = []
    for t in table.targets:
        ours = (
            Value(None, reason="no measure")
            if t.measure is None
            else evaluate(t.measure, data, lookup, table.acceptance)
        )
        out.append(check_target(t, ours, table.acceptance))
    return out


# ---------------------------------------------------------------------------
# §12.2 claims
# ---------------------------------------------------------------------------


def _round_interval(c: float) -> tuple[float, float]:
    return max(0.0, c - 0.005), min(1.0, c + 0.005)


def _diff(
    left: Value, right: Value, m_left: Measure, acc: Acceptance
) -> tuple[Estimate, str]:
    a, b = left.units, right.units
    if a and b and set(a) == set(b) and len(a) >= 2:
        keys = sorted(a)
        est = paired_bootstrap_diff_ci(
            [a[k] for k in keys],
            [b[k] for k in keys],
            n_boot=acc.n_boot,
            alpha=acc.alpha,
            seed=acc.seed,
        )
        return est, "paired_bootstrap"
    if m_left.kind == "rate" and left.k is not None and right.k is not None:
        return (
            newcombe_diff_ci(left.k, left.n, right.k, right.n, acc.alpha),
            "newcombe",
        )
    le, re_ = left.est, right.est
    return (
        Estimate(le.value - re_.value, le.lo - re_.hi, le.hi - re_.lo),
        "interval_difference",
    )


def _decide(op: str, d: Estimate) -> bool:
    return {
        "lt": d.value < 0,
        "gt": d.value > 0,
        "ll": d.hi < 0,
        "gg": d.lo > 0,
        "le": d.lo <= 0,
        "ge": d.hi >= 0,
        "approx": d.lo <= 0 <= d.hi,
        "eq": abs(d.value) <= _EQ_TOL,
    }[op]


def evaluate_condition(
    cond: Condition, data: Records, lookup: Lookup, acc: Acceptance
) -> ConditionResult:
    """Evaluate one claim condition (operator semantics: module doc)."""
    left = evaluate(cond.left, data, lookup, acc)
    if left.missing:
        return ConditionResult(cond, None, left, None, None, left.reason)
    if cond.op == "zero":
        if left.k is None:
            raise TargetSpecError("`zero` needs a count measure")
        return ConditionResult(cond, left.k == 0, left, None, None, "count")
    if isinstance(cond.right, float):
        c = cond.right
        if cond.op == "approx" and cond.left.kind == "rate":
            ci = clopper_pearson_ci(left.k, left.n, acc.alpha)
            holds = _overlap((ci.lo, ci.hi), _round_interval(c))
            d = Estimate(ci.value - c, ci.lo - c, ci.hi - c)
            return ConditionResult(
                cond, holds, left, None, d, "clopper_pearson"
            )
        e = left.est
        d = Estimate(e.value - c, e.lo - c, e.hi - c)
        return ConditionResult(cond, _decide(cond.op, d), left, None, d, "ci")
    right = evaluate(cond.right, data, lookup, acc)
    if right.missing:
        return ConditionResult(cond, None, left, right, None, right.reason)
    d, method = _diff(left, right, cond.left, acc)
    return ConditionResult(cond, _decide(cond.op, d), left, right, d, method)


def evaluate_claims(
    table: TargetTable, data: Records, lookup: Lookup
) -> list[ClaimResult]:
    """Evaluate every claim; a claim with any missing condition is None."""
    out = []
    for claim in table.claims:
        res = tuple(
            evaluate_condition(c, data, lookup, table.acceptance)
            for c in claim.conditions
        )
        holds: bool | None = all(r.holds for r in res)
        if any(r.holds is None for r in res):
            holds = None if all(r.holds is not False for r in res) else False
        out.append(ClaimResult(claim, holds, res))
    return out


# ---------------------------------------------------------------------------
# §12.3 null criteria
# ---------------------------------------------------------------------------


def _verifier(rec: Mapping[str, Any]) -> str:
    return str((rec.get("cell") or {}).get("verifier", ""))


def null_studies(data: Records) -> dict[str, list[Mapping[str, Any]]]:
    """Group null-regime records by study (`cell.study`, else experiment)."""
    out: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for rows in data.values():
        for r in rows:
            if r.get("regime") == "null":
                study = (r.get("cell") or {}).get("study") or r["experiment"]
                out[str(study)].append(r)
    return dict(out)


def tail_tests(data: Records, spec: NullSpec) -> list[dict[str, Any]]:
    """Exact one-sided binomial tests of null tail frequencies with Holm.

    One test per (study, verifier, layer, alpha), pooling lengths: H0
    "P(p <= alpha) <= alpha", p-value `P(X >= x | n, alpha)`; Holm over
    the whole family at `holm_alpha`. NaN log p values are not counted
    (they are invalid outputs, a separate criterion).

    Returns:
        One dict per test (study, verifier, layer, alpha, x, n, freq,
        log_p, log_p_holm, reject).
    """
    tests = []
    studies = null_studies(data)
    for study, alphas in spec.alphas.items():
        by_ver: dict[str, list] = defaultdict(list)
        for r in studies.get(study, ()):
            by_ver[_verifier(r)].append(r)
        for ver in sorted(by_ver):
            for layer, fld in spec.layers.items():
                vals = [r.get(fld) for r in by_ver[ver]]
                vals = [float(v) for v in vals if v is not None]
                vals = [v for v in vals if not math.isnan(v)]
                if not vals:
                    continue
                for a in alphas:
                    x = sum(v <= math.log(a) for v in vals)
                    tests.append(
                        {
                            "study": study,
                            "verifier": ver,
                            "layer": layer,
                            "alpha": a,
                            "x": int(x),
                            "n": len(vals),
                            "freq": x / len(vals),
                            "log_p": log_p_binom_upper(int(x), len(vals), a),
                        }
                    )
    if tests:
        adj = holm_adjust([t["log_p"] for t in tests])
        for t, lp in zip(tests, adj, strict=True):
            t["log_p_holm"] = float(lp)
            t["reject"] = bool(lp <= math.log(spec.holm_alpha))
    return tests


def _count(rows: Sequence[Mapping[str, Any]], metric: str) -> tuple[int, int]:
    vals = [metric_value(r, metric) for r in rows]
    vals = [v for v in vals if v is not None]
    return int(sum(bool(v) for v in vals)), len(vals)


def null_criteria(data: Records, spec: NullSpec) -> dict[str, Any]:
    """Evaluate the §12.3 null and calibration criteria.

    Criteria (each True, False or None when its data are missing):
    `tails` (no Holm rejection; every study tested), `misattributions`
    (zero over all replay and real records), `null_auth` (zero private
    authentications on null and cross-key records), `invalid` (no record
    flagged invalid, A29), `audits` (brute force agrees with the
    threshold algorithm on >= audit_min passages per audited study).

    Returns:
        JSON-able result with per-criterion details and `holds`.
    """
    tests = tail_tests(data, spec)
    tested = {t["study"] for t in tests}
    tails = (
        None
        if tested != set(spec.alphas)
        else not any(t["reject"] for t in tests)
    )
    every = [r for rows in data.values() for r in rows]
    decided = [r for r in every if r.get("regime") in ("replay", "real")]
    k_mis, n_mis = _count(decided, "misattribution")
    tally = [r for e in spec.tally_experiments for r in data.get(e, ())]
    k_tally, n_tally = _count(tally, "misattribution")
    nulls = [r for r in every if r.get("regime") == "null"]
    cross = [r for e in spec.cross_key_experiments for r in data.get(e, ())]
    k_auth, n_auth = _count(nulls + cross, "priv_auth")
    k_inv, n_inv = _count(every, "invalid")
    audits: dict[str, dict[str, int]] = {}
    studies = null_studies(data)
    for study in spec.audited_studies:
        rows = [r for r in studies.get(study, ()) if r.get("audit")]
        bad = sum(r.get("audit_agree") is False for r in rows)
        audits[study] = {"audited": len(rows), "disagree": int(bad)}
    disagree = sum(a["disagree"] for a in audits.values())
    short = any(a["audited"] < spec.audit_min for a in audits.values())
    crit = {
        "tails": tails,
        "misattributions": None if n_mis == 0 else k_mis == 0,
        "null_auth": None if not nulls else k_auth == 0,
        "invalid": None if not nulls else k_inv == 0,
        "audits": False if disagree else (None if short else True),
    }
    holds: bool | None = all(v is True for v in crit.values())
    if any(v is False for v in crit.values()):
        holds = False
    elif any(v is None for v in crit.values()):
        holds = None
    return {
        "holds": holds,
        "criteria": crit,
        "tail_tests": tests,
        "misattribution": {
            "k": k_mis,
            "n": n_mis,
            "bound_95": cp_upper_bound(k_mis, n_mis) if n_mis else None,
            "tally_k": k_tally,
            "tally_n": n_tally,
            "tally_bound_95": cp_upper_bound(k_tally, n_tally)
            if n_tally
            else None,
            "draft_tally_n": spec.draft_tally_n,
            "tally_n_ge_draft": n_tally >= spec.draft_tally_n,
        },
        "null_auth": {"k": k_auth, "n": n_auth},
        "invalid": {"k": k_inv, "n": n_inv},
        "audits": audits,
    }


# ---------------------------------------------------------------------------
# §12.4 verdict and rendering
# ---------------------------------------------------------------------------


def verdict(
    results: Sequence[TargetResult],
    claims: Sequence[ClaimResult],
    null: Mapping[str, Any],
    acc: Acceptance,
) -> dict[str, Any]:
    """Return the §12.4 verdict.

    Validated: consistent fraction >= `acc.validated`, every claim and
    every null criterion holds. Partially validated: null criteria hold
    and fraction >= `acc.partial`. Otherwise not validated. While any
    target, claim or criterion lacks data the verdict is "incomplete"
    and `provisional` gives the rule applied to what exists (a False
    claim or criterion already decides it).

    Returns:
        JSON-able verdict with counts, failing and missing ids.
    """
    scored = [r for r in results if r.target.role in ("target", "null")]
    rates = [r for r in scored if r.target.role == "target"]
    evaluated = [r for r in rates if r.status != "missing"]
    consistent = [r for r in evaluated if r.status == "consistent"]
    frac = len(consistent) / len(evaluated) if evaluated else 0.0
    zeros_ok = all(
        r.status == "consistent"
        for r in scored
        if r.target.role == "null" and r.status != "missing"
    )
    claims_hold = [c.holds for c in claims]
    null_holds = null.get("holds")
    null_ok = null_holds is True and zeros_ok
    claims_ok = all(h is True for h in claims_hold)
    if frac >= acc.validated and claims_ok and null_ok:
        provisional = "validated"
    elif (null_holds is not False and zeros_ok) and frac >= acc.partial:
        provisional = "partially validated"
    else:
        provisional = "not validated"
    missing = [r.target.id for r in scored if r.status == "missing"]
    incomplete = (
        bool(missing)
        or any(h is None for h in claims_hold)
        or null_holds is None
    )
    decided_bad = null_holds is False or not zeros_ok
    final = "incomplete" if incomplete and not decided_bad else provisional
    return {
        "verdict": final,
        "provisional": provisional,
        "n_targets": len(rates),
        "n_evaluated": len(evaluated),
        "n_consistent": len(consistent),
        "fraction_consistent": frac,
        "thresholds": {"validated": acc.validated, "partial": acc.partial},
        "claims": {c.claim.id: c.holds for c in claims},
        "claims_hold": claims_ok,
        "null_holds": null_holds,
        "null_zero_targets_ok": zeros_ok,
        "failing": [
            {
                "id": r.target.id,
                "reported": r.target.value,
                "ours": None if r.ours.missing else r.ours.est.value,
                "direction": "above" if r.direction > 0 else "below",
                "detail": r.detail,
            }
            for r in scored
            if r.status == "inconsistent"
        ],
        "missing": missing,
    }


def _fmt(x: float | None, decimals: int) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "-"
    return f"{x:.{decimals}f}"


def _places(t: Target) -> int:
    return 0 if t.kind == "count" else t.decimals


def _fmt_reported(t: Target) -> str:
    if t.value is None:
        return "-"
    d = _places(t)
    if isinstance(t.value, tuple):
        return f"{_fmt(t.value[0], d)}-{_fmt(t.value[1], d)}"
    return _fmt(t.value, d)


_MARK = {
    "consistent": "ok",
    "inconsistent": "FAIL",
    "missing": "missing",
    "info": "info",
    "restatement": "restated",
}


def table_rows(results: Sequence[TargetResult]) -> list[dict[str, Any]]:
    """Flat rows (one per target) for the CSV target table."""
    rows = []
    for r in results:
        t, est = r.target, r.ours.est
        rows.append(
            {
                "id": t.id,
                "target": t.target,
                "table": t.table,
                "row": t.row,
                "col": t.col,
                "tex": t.tex,
                "kind": t.kind,
                "role": t.role,
                "reported": _fmt_reported(t),
                "n_paper": t.n_paper,
                "ours": None if est is None else est.value,
                "ours_lo": None if est is None else est.lo,
                "ours_hi": None if est is None else est.hi,
                "k": r.ours.k,
                "n": r.ours.n,
                "status": r.status,
                "method": r.method,
                "interval_lo": None if r.interval is None else r.interval.lo,
                "interval_hi": None if r.interval is None else r.interval.hi,
                "detail": r.detail,
            }
        )
    return rows


def render_markdown(
    results: Sequence[TargetResult],
    claims: Sequence[ClaimResult],
    null: Mapping[str, Any],
    verdict_: Mapping[str, Any],
) -> str:
    """Render paper-style tables (ours (reported) mark) plus claims/nulls.

    Each table keeps the draft's rows and columns; entries of one cell
    (e.g. AI / Org / Priv) are joined with " / ".
    """
    lines = [
        "# PPW replication: ours vs the draft",
        "",
        f"**Verdict: {verdict_['verdict']}** (provisional: "
        f"{verdict_['provisional']}; {verdict_['n_consistent']}/"
        f"{verdict_['n_evaluated']} evaluated targets consistent, "
        f"{len(verdict_['missing'])} missing).",
        "",
        "Entries: ours (reported) mark; ok = consistent per §12.1, FAIL ="
        " inconsistent, missing = no data, info = reported only.",
    ]
    tables: dict[str, list[TargetResult]] = {}
    for r in results:
        tables.setdefault(r.target.table, []).append(r)
    for name, rs in tables.items():
        cols = list(dict.fromkeys(r.target.col for r in rs))
        rows = list(dict.fromkeys(r.target.row for r in rs))
        cells: dict[tuple[str, str], list[str]] = defaultdict(list)
        for r in rs:
            t, est = r.target, r.ours.est
            ours = "-" if est is None else _fmt(est.value, _places(t))
            cells[t.row, t.col].append(
                f"{ours} ({_fmt_reported(t)}) {_MARK[r.status]}"
            )
        lines += ["", f"## {name}", ""]
        lines.append("| | " + " | ".join(cols) + " |")
        lines.append("|---" * (len(cols) + 1) + "|")
        for row in rows:
            entries = [" / ".join(cells.get((row, c), ["-"])) for c in cols]
            lines.append(f"| {row} | " + " | ".join(entries) + " |")
    lines += ["", "## Qualitative claims (§12.2)", ""]
    lines.append("| Claim | Holds | Conditions |")
    lines.append("|---|---|---|")
    for c in claims:
        parts = []
        for cr in c.conditions:
            mark = {True: "yes", False: "NO", None: "missing"}[cr.holds]
            d = cr.diff
            ci = (
                ""
                if d is None
                else f" d={d.value:.3f} [{d.lo:.3f}, {d.hi:.3f}]"
            )
            parts.append(f"{cr.condition.label or cr.condition.op}: {mark}{ci}")
        holds = {True: "yes", False: "NO", None: "missing"}[c.holds]
        lines.append(
            f"| {c.claim.id} {c.claim.text} | {holds} | "
            + "; ".join(parts)
            + " |"
        )
    lines += ["", "## Null and calibration criteria (§12.3)", ""]
    for name, ok in null.get("criteria", {}).items():
        lines.append(f"- {name}: {ok}")
    mis = null.get("misattribution", {})
    if mis:
        lines.append(
            f"- misattributions: {mis.get('k')} of {mis.get('n')} decided "
            f"records (95% bound {mis.get('bound_95')}); replay tally "
            f"{mis.get('tally_k')} of {mis.get('tally_n')} (draft "
            f"{mis.get('draft_tally_n')})"
        )
    return "\n".join(lines) + "\n"
