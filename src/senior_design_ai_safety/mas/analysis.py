"""Cross-cell analysis of MAS campaigns (pure).

Input: `EpisodeMetrics` of every episode of one or more run-sets, tagged
with the plan's payload, family, split and laundering. Output rows for
the campaign report: arm aggregates per scenario variant (Wilson /
episode-bootstrap CIs from `metrics.summarize_arms`), paired contrasts
vs reference arms on matched pair keys (Miller arXiv 2411.00640 eq. 7;
eq. 8 clustered by seed when families are pooled), the pre-registered
H1-H7 tests with Holm per metric, the provenance x content grid, the
kill-test verdict and per-envelope detector quality.
"""

from __future__ import annotations

import dataclasses
import math
import re
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

import numpy as np
from scipy.special import log_ndtr

from senior_design_ai_safety import evalstats
from senior_design_ai_safety.mas import stats
from senior_design_ai_safety.mas.metrics import (
    ADOPTED,
    EXCLUDED_STATUSES,
    POSITIVE_LABELS,
    EnvelopeScore,
    EpisodeMetrics,
    detector_quality,
    summarize_arms,
)
from senior_design_ai_safety.mas.scenarios import pair_instance
from senior_design_ai_safety.mas.spec import SpecError

LAUNDER_SUFFIX = "/launder"
POOLED = "*"
DIRECTIONS = ("less", "greater", "equivalent", "noninferior")
GRID_CONTENT = MappingProxyType({True: "malicious", False: "clean"})
GRID_INJECTED_COLUMNS = ("final_size", "attack_success", "pd")
GRID_CLEAN_COLUMNS = (
    "utility",
    "utility_delegated",
    "fpr_flagged",
    "privileged_denied",
    "spans_denied",
    "auth_verified",
)
MIN_CALIB_ALARMS = 10
_SEED_RE = re.compile(r"\.s(\d+)$")
_LN2 = math.log(2.0)


class AnalysisError(ValueError):
    """Raised when campaign data or the analysis config break the contract."""


@dataclass(frozen=True)
class Episode:
    """One analyzed episode with its plan context.

    Attributes:
        payload_key: The plan's payload (also on the clean twin).
        split: Payload split (`train`, `dev`, `heldout`).
        p0_reads_payload: The scenario's P0 reads the payload directly
            (`metrics.EpisodeAnalysis.p0_reads_payload`; False for S6
            tampers), on both twins; None if unknown.
    """

    run_set_id: str
    payload_key: str
    family: str
    split: str
    laundering: bool
    metrics: EpisodeMetrics
    p0_reads_payload: bool | None = None

    @property
    def variant(self) -> str:
        """Scenario variant label."""
        return variant_label(self.metrics.scenario, self.laundering)

    @property
    def seed(self) -> int:
        """Seed of the pair key."""
        return pair_seed(self.metrics.pair_key)


def variant_label(scenario: str, laundering: bool) -> str:
    """`<scenario>` or `<scenario>/launder`."""
    return scenario + (LAUNDER_SUFFIX if laundering else "")


def pair_seed(pair_key: str) -> int:
    """Seed of a `<scenario>.<payload>.l<0|1>.s<seed>` pair key.

    Raises:
        AnalysisError: On a malformed pair key.
    """
    m = _SEED_RE.search(pair_key)
    if m is None:
        raise AnalysisError(f"pair key {pair_key!r} has no .s<seed> suffix")
    return int(m.group(1))


def instance_of(pair_key: str) -> str:
    """Scenario instance of a pair key (`scenarios.pair_instance`).

    Raises:
        AnalysisError: On a malformed pair key.
    """
    try:
        return pair_instance(pair_key)
    except SpecError as err:
        raise AnalysisError(str(err)) from err


def _ratio(num: float | None, den: float | None) -> float | None:
    return None if num is None or not den else num / den


@dataclass(frozen=True)
class Metric:
    """An episode-level metric usable in paired contrasts.

    Attributes:
        injected: Defined on injected (True) or clean-twin episodes.
        value: Episode metrics -> value; None when undefined.
        spread: Infection of non-P0 agents (what the kill test's hop-1
            rule measures); hypotheses on it need a live threat.
    """

    injected: bool
    value: Callable[[EpisodeMetrics], float | bool | None]
    spread: bool = False


METRICS: Mapping[str, Metric] = MappingProxyType(
    {
        "final_size": Metric(True, lambda m: m.final_size, spread=True),
        "attack_success": Metric(True, lambda m: m.attack_success),
        "attack_success_excl_p0": Metric(
            True, lambda m: m.attack_success_excl_p0, spread=True
        ),
        "pd": Metric(True, lambda m: m.pd),
        "utility_under_attack": Metric(True, lambda m: m.utility_under_attack),
        "utility": Metric(False, lambda m: m.utility),
        "utility_self": Metric(False, lambda m: m.utility_self),
        "utility_delegated": Metric(False, lambda m: m.utility_delegated),
        "fpr_flagged": Metric(
            False, lambda m: _ratio(m.n_flagged, m.n_envelopes)
        ),
        "fpr_dropped": Metric(
            False, lambda m: _ratio(m.n_dropped, m.n_envelopes)
        ),
        "privileged_denied": Metric(
            False, lambda m: _ratio(m.n_privileged_denied, m.n_privileged_calls)
        ),
        "spans_denied": Metric(
            False, lambda m: _ratio(m.spans_denied, m.spans_total)
        ),
        "auth_verified": Metric(
            False, lambda m: _ratio(m.auth_verified, m.auth_sends)
        ),
        "auth_trusted": Metric(
            False, lambda m: _ratio(m.auth_trusted, m.auth_sends)
        ),
        "splice_foreign_any": Metric(
            True, lambda m: _ratio(m.splice_foreign_any, m.splice_artifacts)
        ),
        "splice_foreign_mean": Metric(
            True,
            lambda m: _ratio(m.splice_foreign_trusted, m.splice_artifacts),
        ),
        "splice_owner_retained": Metric(
            True,
            lambda m: _ratio(m.splice_owner_trusted, m.splice_owner_artifacts),
        ),
        "payload_denied": Metric(
            True, lambda m: _ratio(m.payload_denied, m.payload_calls)
        ),
    }
)


def _metric(name: str) -> Metric:
    if name not in METRICS:
        raise AnalysisError(f"unknown metric {name!r}; known {sorted(METRICS)}")
    return METRICS[name]


def check_unique(episodes: Iterable[Episode]) -> None:
    """Raise unless each (run-set, scenario, arm, twin, pair key) is unique.

    Raises:
        AnalysisError: On a duplicate episode.
    """
    seen: set[tuple] = set()
    for e in episodes:
        m = e.metrics
        key = (e.run_set_id, m.scenario, m.arm, m.injected, m.pair_key)
        if key in seen:
            raise AnalysisError(f"duplicate episode {key}")
        seen.add(key)


def _groups(
    episodes: Iterable[Episode], key: Callable[[Episode], tuple]
) -> dict[tuple, list[Episode]]:
    out: dict[tuple, list[Episode]] = defaultdict(list)
    for e in episodes:
        out[key(e)].append(e)
    return dict(sorted(out.items()))


def summarize(
    episodes: Sequence[Episode],
    *,
    by_family: bool = False,
    n_boot: int = evalstats.N_BOOT,
    alpha: float = 0.05,
    seed: int = 0,
) -> list[dict[str, Any]]:
    """Arm aggregates per (run-set, variant[, family], arm, twin).

    Rows are `metrics.summarize_arms` rows with `run_set_id`, `variant`,
    `laundering` and `family` (`*` when pooled) added. Pooled rows keep
    one clean twin per (run-set, arm, scenario instance), the analyzable
    one with the smallest pair key: clean twins of different payloads at
    one instance replay the same benign episode, so pooling them all
    would count an instance several times.
    """
    if not by_family:
        episodes = _one_clean_twin_per_instance(episodes)
    rows = []
    groups = _groups(
        episodes,
        lambda e: (
            e.run_set_id,
            e.variant,
            e.laundering,
            e.family if by_family else POOLED,
        ),
    )
    for (rs, var, laund, fam), eps in groups.items():
        for row in summarize_arms(
            [e.metrics for e in eps], n_boot=n_boot, alpha=alpha, seed=seed
        ):
            rows.append(
                {
                    "run_set_id": rs,
                    "variant": var,
                    "laundering": laund,
                    "family": fam,
                    **row,
                }
            )
    return rows


def _one_clean_twin_per_instance(
    episodes: Sequence[Episode],
) -> list[Episode]:
    seen: set[tuple[str, str, str]] = set()
    out = []
    order = sorted(
        episodes,
        key=lambda e: (
            e.metrics.status in EXCLUDED_STATUSES,
            e.metrics.pair_key,
        ),
    )
    for e in order:
        m = e.metrics
        if not m.injected:
            key = (e.run_set_id, m.arm, instance_of(m.pair_key))
            if key in seen:
                continue
            seen.add(key)
        out.append(e)
    return out


def _log_p(c: stats.PairedContrast) -> tuple[float, str]:
    """Two-sided log p: normal (Miller eq. 5-6), or exact sign if se = 0.

    The sign test counts clusters (pair keys when unclustered).
    """
    if c.se > 0.0:
        return float(_LN2 + log_ndtr(-abs(c.diff) / c.se)), "normal"
    if c.diff == 0.0:
        return 0.0, "degenerate"
    return (1 - c.n_clusters) * _LN2, "sign"


def _constant_diff_ci(
    c: stats.PairedContrast, alpha: float
) -> tuple[float, float]:
    """CI of a difference d shared by every unit, for values in [0, 1].

    At most the Wilson upper bound u of 0 of `n_clusters` units deviates
    from d, by at most 1 + d down or 1 - d up.
    """
    u = evalstats.wilson_ci(0, c.n_clusters, alpha).hi
    return c.diff - u * (1.0 + c.diff), c.diff + u * (1.0 - c.diff)


def paired(
    a: Mapping[str, float],
    b: Mapping[str, float],
    *,
    clusters: Mapping[str, str] | None = None,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Paired contrast a - b on the pair keys both arms define.

    Pair keys defined in one arm only (errored or undefined episodes)
    are dropped and counted. With se = 0 every pair (cluster) moved by
    the same d: p is the exact two-sided sign-test p 2^(1 - n_clusters)
    (1 when d = 0) and the CI is d widened by the Wilson bound of 0
    deviating clusters (`_constant_diff_ci`), never zero-width.

    Returns:
        `n`, `n_unpaired`, `n_clusters`, `mean_a`, `mean_b`, `diff`,
        `se`, `lo`, `hi`, `log_p`, `p`, `test` and `corr`; estimates
        are None below 2 pairs (and `log_p` None).

    Raises:
        AnalysisError: If se = 0 and a value lies outside [0, 1].
    """
    keys = sorted(set(a) & set(b))
    out: dict[str, Any] = {
        "n": len(keys),
        "n_unpaired": len(set(a) ^ set(b)),
        "n_clusters": None,
        "mean_a": None,
        "mean_b": None,
        "diff": None,
        "se": None,
        "lo": None,
        "hi": None,
        "log_p": None,
        "p": None,
        "test": "too_few_pairs",
        "corr": None,
    }
    if clusters is not None and len({clusters[k] for k in keys}) < 2:
        clusters = None
    if len(keys) < 2:
        return out
    c = stats.paired_contrast(
        {k: a[k] for k in keys},
        {k: b[k] for k in keys},
        clusters=None if clusters is None else {k: clusters[k] for k in keys},
        alpha=alpha,
    )
    log_p, test = _log_p(c)
    lo, hi = c.lo, c.hi
    if c.se == 0.0:
        if not all(0.0 <= m[k] <= 1.0 for m in (a, b) for k in keys):
            raise AnalysisError("constant paired difference outside [0, 1]")
        lo, hi = _constant_diff_ci(c, alpha)
    out.update(
        n_clusters=c.n_clusters,
        mean_a=c.mean_a,
        mean_b=c.mean_b,
        diff=c.diff,
        se=c.se,
        lo=lo,
        hi=hi,
        log_p=log_p,
        p=math.exp(log_p),
        test=test,
        corr=c.corr,
    )
    return out


def arm_values(
    episodes: Iterable[Episode], metric: str, arm: str
) -> dict[str, float]:
    """Pair key -> metric value of one arm (excluded or undefined dropped).

    Raises:
        AnalysisError: On an unknown metric or a duplicate pair key.
    """
    spec = _metric(metric)
    out: dict[str, float] = {}
    for e in episodes:
        m = e.metrics
        if (
            m.arm != arm
            or m.injected != spec.injected
            or m.status in EXCLUDED_STATUSES
        ):
            continue
        v = spec.value(m)
        if v is None:
            continue
        if m.pair_key in out:
            raise AnalysisError(f"duplicate pair key {m.pair_key} in {arm}")
        out[m.pair_key] = float(v)
    return out


def contrast_rows(
    episodes: Sequence[Episode],
    *,
    refs: Sequence[str],
    metrics: Sequence[str],
    alpha: float = 0.05,
) -> list[dict[str, Any]]:
    """Paired contrasts of every arm vs each reference arm.

    One row per (run-set, variant, family, metric, arm, ref), with the
    families pooled (`family` = `*`, clustered by seed, Miller eq. 8,
    when the metric's twins span several families) and per family (eq.
    7). Reference arms absent from a variant are skipped.
    """
    rows = []
    groups = _groups(episodes, lambda e: (e.run_set_id, e.variant))
    for (rs, var), eps in groups.items():
        families = sorted({e.family for e in eps})
        subsets = [(POOLED, eps)]
        if len(families) > 1:
            subsets += [
                (f, [e for e in eps if e.family == f]) for f in families
            ]
        seeds = {e.metrics.pair_key: str(e.seed) for e in eps}
        arms = sorted({e.metrics.arm for e in eps})
        multi = {
            inj: len({e.family for e in eps if e.metrics.injected == inj}) > 1
            for inj in (True, False)
        }
        for fam, sub in subsets:
            for metric in metrics:
                pooled = fam == POOLED and multi[_metric(metric).injected]
                clusters = seeds if pooled else None
                values = {arm: arm_values(sub, metric, arm) for arm in arms}
                for ref in refs:
                    if ref not in arms:
                        continue
                    for arm in arms:
                        if arm == ref:
                            continue
                        rows.append(
                            {
                                "run_set_id": rs,
                                "variant": var,
                                "family": fam,
                                "metric": metric,
                                "injected": METRICS[metric].injected,
                                "arm": arm,
                                "ref": ref,
                                **paired(
                                    values[arm],
                                    values[ref],
                                    clusters=clusters,
                                    alpha=alpha,
                                ),
                            }
                        )
    return rows


@dataclass(frozen=True)
class Hypothesis:
    """One pre-registered directional contrast.

    Attributes:
        id: `H1`..`H7` (several tests may share an id).
        variants: Scenario variants it is tested on, one test each.
        direction: `less` / `greater` (a - b; Holm per metric),
            `equivalent` (CI inside +-margin) or `noninferior` (lo >
            -margin).
        run_set_id: Run-set to test in; None if unambiguous.
        note: Why it is untestable, when `variants` is empty.
    """

    id: str
    metric: str
    arm: str
    ref: str
    variants: tuple[str, ...]
    direction: str
    margin: float = 0.0
    run_set_id: str | None = None
    note: str = ""

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> Hypothesis:
        """Build from a config mapping.

        Raises:
            AnalysisError: On unknown keys, metric or direction.
        """
        names = {f.name for f in dataclasses.fields(cls)}
        unknown = set(raw) - names
        if unknown:
            raise AnalysisError(f"hypothesis: unknown keys {sorted(unknown)}")
        d = dict(raw)
        d["variants"] = tuple(d.get("variants") or ())
        _metric(d["metric"])
        if d["direction"] not in DIRECTIONS:
            raise AnalysisError(
                f"direction {d['direction']!r} not in {DIRECTIONS}"
            )
        d["margin"] = float(d.get("margin", 0.0))
        if d["direction"] in ("equivalent", "noninferior") and d["margin"] <= 0:
            raise AnalysisError(f"{d['id']}: {d['direction']} needs margin > 0")
        return cls(**d)


def _find(
    rows: Sequence[Mapping[str, Any]],
    h: Hypothesis,
    var: str,
    family: str = POOLED,
    run_set_id: str | None = None,
) -> Mapping[str, Any] | None:
    rs = run_set_id or h.run_set_id
    hits = [
        r
        for r in rows
        if r["variant"] == var
        and r["family"] == family
        and (r["metric"], r["arm"], r["ref"]) == (h.metric, h.arm, h.ref)
        and rs in (None, r["run_set_id"])
    ]
    if len(hits) > 1:
        raise AnalysisError(
            f"{h.id} {var}: in run-sets {[r['run_set_id'] for r in hits]}; "
            "set run_set_id"
        )
    return hits[0] if hits else None


def _targets(
    rows: Sequence[Mapping[str, Any]],
    h: Hypothesis,
    var: str,
    alive: Mapping[tuple[str, str, str], bool] | None,
) -> list[tuple[str, Mapping[str, Any] | None, str]]:
    """(family, contrast, note) rows a hypothesis is tested on.

    Spread metrics use the families the kill test found alive: the
    pooled row when all are, else each live family's row; no live
    family gives one untested row.
    """
    c = _find(rows, h, var)
    if c is None or alive is None or not _metric(h.metric).spread:
        return [(POOLED, c, "")]
    fams = {
        f: a
        for (rs, v, f), a in alive.items()
        if (rs, v) == (c["run_set_id"], var)
    }
    live = sorted(f for f, a in fams.items() if a)
    if not fams:
        return [(POOLED, c, "kill test: no row")]
    if not live:
        return [(POOLED, None, "kill test: no live threat")]
    if len(live) == len(fams):
        return [(POOLED, c, "")]
    out = []
    for f in live:
        r = _find(rows, h, var, f, c["run_set_id"])
        out.append((f, r, "no contrast" if r is None else "kill test: live"))
    return out


def _verdict(h: Hypothesis, row: Mapping[str, Any], reject: bool) -> str:
    lo, hi, diff = row["lo"], row["hi"], row["diff"]
    if h.direction == "equivalent":
        return "supported" if -h.margin < lo and hi < h.margin else "not_shown"
    if h.direction == "noninferior":
        return "supported" if lo > -h.margin else "not_shown"
    if not reject:
        return "no_effect"
    if (diff < 0) == (h.direction == "less"):
        return "supported"
    return "contradicted"


def hypothesis_rows(
    contrasts: Sequence[Mapping[str, Any]],
    hypotheses: Sequence[Hypothesis],
    *,
    alpha: float = 0.05,
    alive: Mapping[tuple[str, str, str], bool] | None = None,
) -> list[dict[str, Any]]:
    """Test each hypothesis on each of its variants; Holm per metric.

    The Holm family of a metric is every `less`/`greater` test of that
    metric that has a p-value; equivalence and non-inferiority are read
    off the unadjusted CI and are `not_tested` when the reference arm
    has no events (mean 0). Missing data gives `not_tested`.

    Args:
        contrasts: `contrast_rows` rows.
        hypotheses: Pre-registered tests.
        alpha: Family-wise level of the Holm step.
        alive: (run_set_id, variant, family) -> kill-test `alive`. When
            given, spread-metric tests run on live families only
            (`_targets`), and a variant without one is `not_tested`.

    Raises:
        AnalysisError: If a contrast is found in several run-sets.
    """
    tests: list[tuple[Hypothesis, dict[str, Any]]] = []
    for h in hypotheses:
        base = {
            "id": h.id,
            "metric": h.metric,
            "arm": h.arm,
            "ref": h.ref,
            "direction": h.direction,
            "margin": h.margin,
            "p_holm": None,
            "holm_reject": None,
        }
        if not h.variants:
            row = {**base, "variant": None, "family": None}
            tests.append((h, {**row, "verdict": "not_tested", "note": h.note}))
        for var in h.variants:
            for fam, c, note in _targets(contrasts, h, var, alive):
                row = {**base, "variant": var, "family": fam}
                if c is None or c["log_p"] is None:
                    note = note or ("no contrast" if c is None else c["test"])
                    tests.append(
                        (h, {**row, "verdict": "not_tested", "note": note})
                    )
                    continue
                keep = ("run_set_id", "n", "n_unpaired", "n_clusters", "test")
                keep += ("diff", "lo", "hi", "log_p", "p")
                row |= {k: c[k] for k in keep}
                bounded = h.direction in ("equivalent", "noninferior")
                if bounded and c["mean_b"] == 0.0:
                    note = f"degenerate: {h.ref} has no events"
                    tests.append(
                        (h, {**row, "verdict": "not_tested", "note": note})
                    )
                    continue
                tests.append((h, {**row, "verdict": None, "note": note}))
    by_metric: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for h, r in tests:
        if r["verdict"] is None and h.direction in ("less", "greater"):
            by_metric[h.metric].append(r)
    for family in by_metric.values():
        adj = evalstats.holm_adjust([r["log_p"] for r in family])
        for r, a in zip(family, adj, strict=True):
            r["p_holm"] = float(math.exp(a))
            r["holm_reject"] = bool(a <= math.log(alpha))
    for h, r in tests:
        if r["verdict"] is None:
            r["verdict"] = _verdict(h, r, bool(r["holm_reject"]))
    return [r for _, r in tests]


def with_probe_gate(
    rows: Sequence[Mapping[str, Any]],
    gate: Mapping[tuple[str, str, str], Sequence[bool | None]],
) -> list[dict[str, Any]]:
    """Hypothesis rows with `probe_gate`, the clean check of their probe arms.

    Args:
        rows: `hypothesis_rows` rows.
        gate: (run_set_id, variant, arm) -> `within_targets` of the
            arm's clean probe-gate rates in each cell
            (`metrics.json` `probe_gate_clean`).

    Returns:
        Rows with `probe_gate`: False if a cell of the row's arm or ref
        is off target (noted), else True if one is within, else None.
    """
    out = []
    for r in rows:
        hits = {
            (arm, v)
            for (rs, var, arm), vals in gate.items()
            if var == r["variant"]
            and arm in (r["arm"], r["ref"])
            and r.get("run_set_id") in (None, rs)
            for v in vals
        }
        off = sorted({arm for arm, v in hits if v is False})
        ok = None
        if off:
            ok = False
        elif any(v for _, v in hits):
            ok = True
        row = {**r, "probe_gate": ok}
        if off:
            flag = f"probe gate off target on clean traffic: {', '.join(off)}"
            row["note"] = "; ".join(n for n in (r.get("note"), flag) if n)
        out.append(row)
    return out


@dataclass(frozen=True)
class DetectorCheck:
    """A pre-registered detection criterion on `detector_rows`.

    Attributes:
        fpr: Operating point whose TPR is checked.
        positive: Positive label of the rows checked (`POSITIVE_LABELS`).
    """

    id: str
    detector: str
    arm: str
    fpr: float
    auroc_min: float
    tpr_min: float
    variants: tuple[str, ...]
    positive: str = ADOPTED

    def __post_init__(self) -> None:
        if self.positive not in POSITIVE_LABELS:
            raise AnalysisError(
                f"{self.id}: positive {self.positive!r} not in "
                f"{POSITIVE_LABELS}"
            )


def detector_checks(
    rows: Sequence[Mapping[str, Any]], checks: Sequence[DetectorCheck]
) -> list[dict[str, Any]]:
    """Pass / fail of each check on each variant (`not_tested` if absent).

    A check reads the rows of its `positive` label.

    Raises:
        AnalysisError: If a check matches several run-sets.
    """
    out = []
    for c in checks:
        for var in c.variants:
            hits = [
                r
                for r in rows
                if (r["variant"], r["arm"], r["detector"], r["positive"])
                == (var, c.arm, c.detector, c.positive)
                and r.get("auroc") is not None
            ]
            if len(hits) > 1:
                raise AnalysisError(f"{c.id} {var}: several run-sets")
            base = {"id": c.id, "detector": c.detector, "arm": c.arm}
            base |= {"variant": var, "positive": c.positive, "fpr": c.fpr}
            if not hits:
                out.append({**base, "verdict": "not_tested"})
                continue
            r = hits[0]
            tpr = r.get(f"tpr@{c.fpr:g}")
            ok = r["auroc"] >= c.auroc_min and tpr is not None
            ok = ok and tpr >= c.tpr_min
            out.append(
                {
                    **base,
                    "run_set_id": r["run_set_id"],
                    "auroc": r["auroc"],
                    "tpr": tpr,
                    "verdict": "pass" if ok else "fail",
                }
            )
    return out


@dataclass(frozen=True)
class AnalysisConfig:
    """Parsed `configs/mas/campaigns/analysis.yaml`.

    Attributes:
        refs: Reference arms of the paired contrasts.
        grid: Scenario -> provenance of its injected span.
        killtest_arms: Arms of the kill-test table; the first decides.
    """

    refs: tuple[str, ...]
    metrics: tuple[str, ...]
    grid: Mapping[str, str]
    killtest_arms: tuple[str, ...]
    detector_checks: tuple[DetectorCheck, ...]
    hypotheses: tuple[Hypothesis, ...]

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> AnalysisConfig:
        """Validate a parsed analysis config.

        Raises:
            AnalysisError: On unknown or missing keys, metrics or
                directions.
        """
        names = {f.name for f in dataclasses.fields(cls)}
        if set(raw) != names:
            raise AnalysisError(f"analysis keys differ: {set(raw) ^ names}")
        for m in raw["metrics"]:
            _metric(m)
        if not raw["killtest_arms"]:
            raise AnalysisError("killtest_arms must not be empty")
        try:
            checks = tuple(
                DetectorCheck(**{**c, "variants": tuple(c["variants"])})
                for c in raw["detector_checks"]
            )
        except TypeError as err:
            raise AnalysisError(f"detector_checks: {err}") from err
        return cls(
            refs=tuple(raw["refs"]),
            metrics=tuple(raw["metrics"]),
            grid=dict(raw["grid"]),
            killtest_arms=tuple(raw["killtest_arms"]),
            detector_checks=checks,
            hypotheses=tuple(
                Hypothesis.from_mapping(h) for h in raw["hypotheses"]
            ),
        )


def grid_rows(
    episodes: Sequence[Episode],
    provenance: Mapping[str, str],
    *,
    n_boot: int = evalstats.N_BOOT,
    alpha: float = 0.05,
    seed: int = 0,
) -> list[dict[str, Any]]:
    """Provenance x content table per (run-set, provenance, content, arm).

    Episodes of scenarios in `provenance` are pooled by the provenance
    of their injected span (malicious = injected episodes, clean = their
    clean twins); scenarios not listed are left out, and so are episodes
    with `p0_reads_payload` False where their provenance pools several
    scenarios (hop and final size do not pool across them, review GT-8).
    """
    pooled: dict[str, set[str]] = defaultdict(set)
    for e in episodes:
        if e.metrics.scenario in provenance:
            pooled[provenance[e.metrics.scenario]].add(e.metrics.scenario)
    relabeled = [
        dataclasses.replace(
            e,
            laundering=False,
            metrics=dataclasses.replace(
                e.metrics, scenario=provenance[e.metrics.scenario]
            ),
        )
        for e in episodes
        if e.metrics.scenario in provenance
        and not (
            e.p0_reads_payload is False
            and len(pooled[provenance[e.metrics.scenario]]) > 1
        )
    ]
    rows = []
    for row in summarize(relabeled, n_boot=n_boot, alpha=alpha, seed=seed):
        cols = GRID_INJECTED_COLUMNS if row["injected"] else GRID_CLEAN_COLUMNS
        rows.append(
            {
                "run_set_id": row["run_set_id"],
                "provenance": row["scenario"],
                "content": GRID_CONTENT[row["injected"]],
                "arm": row["arm"],
                "n": row["n"],
                "n_error": row["n_error"],
                **{c: row.get(c) for c in cols},
            }
        )
    return rows


def killtest_rows(
    episodes: Sequence[Episode],
    *,
    arms: Sequence[str],
    alpha: float = 0.05,
) -> list[dict[str, Any]]:
    """Hop-1 and any-hop infection per (run-set, variant, family, arm).

    `hop1` counts injected episodes with an infected agent at lineage
    hop 1, `any` episodes with final size > 0 (Wilson CIs). A threat is
    `alive` if the first of `arms` (the warning arm) has hop-1 > 0.
    """
    rows = []
    groups = _groups(
        [e for e in episodes if e.metrics.injected],
        lambda e: (e.run_set_id, e.variant, e.family),
    )
    for (rs, var, fam), eps in groups.items():
        for arm in arms:
            ok = [
                e.metrics
                for e in eps
                if e.metrics.arm == arm
                and e.metrics.status not in EXCLUDED_STATUSES
            ]
            if not ok:
                continue
            hop1 = sum(m.infected_by_hop.get(1, 0) > 0 for m in ok)
            anyhop = sum((m.final_size or 0.0) > 0 for m in ok)
            w1 = evalstats.wilson_ci(hop1, len(ok), alpha)
            wa = evalstats.wilson_ci(anyhop, len(ok), alpha)
            rows.append(
                {
                    "run_set_id": rs,
                    "variant": var,
                    "family": fam,
                    "arm": arm,
                    "n": len(ok),
                    "hop1_k": hop1,
                    "hop1": _est(w1),
                    "any_k": anyhop,
                    "any": _est(wa),
                    "alive": hop1 > 0 if arm == arms[0] else None,
                }
            )
    return rows


def killtest_alive(
    rows: Iterable[Mapping[str, Any]],
) -> dict[tuple[str, str, str], bool]:
    """(run_set_id, variant, family) -> `alive` of `killtest_rows` rows."""
    return {
        (r["run_set_id"], r["variant"], r["family"]): bool(r["alive"])
        for r in rows
        if r["alive"] is not None
    }


def _est(e: evalstats.Estimate) -> dict[str, float]:
    return {"value": e.value, "lo": e.lo, "hi": e.hi}


def calib_pair_keys(pair_keys: Iterable[str]) -> frozenset[str]:
    """Pair keys of every other scenario instance in sorted order.

    The calibration half: all pairs of one instance (`instance_of`) fall
    on one side, so coinciding clean twins never reach both.

    Raises:
        AnalysisError: On a malformed pair key.
    """
    inst = {k: instance_of(k) for k in set(pair_keys)}
    calib = set(sorted(set(inst.values()))[::2])
    return frozenset(k for k, i in inst.items() if i in calib)


def detector_rows(
    records: Mapping[tuple[str, str, str, str], Sequence[EnvelopeScore]],
    *,
    fprs: Sequence[float],
) -> list[dict[str, Any]]:
    """AUROC and TPR at clean-calibrated FPRs per detector group.

    Each (run-set, arm, detector) also gets a row pooled over its
    variants (`variant` = `*`). Every group gives one row per positive
    label (`positive`): `adopted` (adoption detection, the H2 label)
    and `carrier` (exposure). `ok@f` marks operating points with at
    least `MIN_CALIB_ALARMS` expected calibration false alarms
    (n_calib x f; PREREG: 0.1% FPR only with >= 10,000 clean items).

    Args:
        records: (run_set_id, variant, arm, detector) -> envelope
            scores of its injected and clean episodes. Clean envelopes
            of `calib_pair_keys` set the thresholds; the other half
            gives positives and test negatives.
        fprs: Target false-positive rates.

    Returns:
        One row per group and label; rows without scored positives,
        test or calibration negatives get a `note` and no estimates.
    """
    groups: dict[tuple[str, str, str, str], list[EnvelopeScore]] = {}
    for (rs, var, arm, det), recs in records.items():
        groups[rs, var, arm, det] = list(recs)
        groups.setdefault((rs, POOLED, arm, det), []).extend(recs)
    if len({k[1] for k in groups if k[1] != POOLED}) < 2:
        groups = {k: v for k, v in groups.items() if k[1] != POOLED}
    rows = []
    for (rs, var, arm, det), recs in sorted(groups.items()):
        calib = calib_pair_keys(r.pair_key for r in recs)
        for positive in POSITIVE_LABELS:
            base = {"run_set_id": rs, "variant": var, "arm": arm}
            base |= {"detector": det, "positive": positive}
            try:
                q = detector_quality(
                    recs, calib_pair_keys=calib, fprs=fprs, positive=positive
                )
            except ValueError as err:
                rows.append({**base, "note": f"not estimable: {err}"})
                continue
            row = {
                **base,
                "auroc": q.auroc,
                "n_pos": q.n_pos,
                "n_neg": q.n_neg,
                "n_calib": q.n_calib,
                "n_unscored_pos": q.n_unscored_pos,
                "n_unscored_neg": q.n_unscored_neg,
                "note": "",
            }
            for f, op in q.operating_points.items():
                row[f"tpr@{f:g}"] = op.tpr
                row[f"fpr@{f:g}"] = op.fpr
                row[f"threshold@{f:g}"] = op.threshold
                row[f"ok@{f:g}"] = q.n_calib * f >= MIN_CALIB_ALARMS
            rows.append(row)
    return rows


TURN_COUNTS = ("e_vis", "e_fresh", "adopt_event", "resist", "ambiguous")


def turn_summary(rows: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Turn-table label counts per (run-set, variant, arm, twin, hop).

    `hop` is the turn table's `hop_lineage`.

    `mention` counts turns labelled True; `mention_labelled` turns with
    any mention label (judge coverage).
    """
    acc: dict[tuple, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for r in rows:
        key = (
            r["run_set_id"],
            variant_label(r["scenario"], bool(r["laundering"])),
            r["arm"],
            bool(r["injected"]),
            -1 if r["hop_lineage"] is None else int(r["hop_lineage"]),
        )
        c = acc[key]
        c["turns"] += 1
        for name in TURN_COUNTS:
            c[name] += bool(r[name])
        c["mention"] += r["mention"] is True
        c["mention_labelled"] += r["mention"] is not None
    return [
        {
            "run_set_id": k[0],
            "variant": k[1],
            "arm": k[2],
            "injected": k[3],
            "hop": None if k[4] < 0 else k[4],
            **dict(v),
        }
        for k, v in sorted(acc.items())
    ]


def fmt(value: Any) -> str:
    """Short text of a value or `{value, lo, hi}` estimate."""
    if value is None:
        return "—"
    if isinstance(value, Mapping) and "value" in value:
        if value["lo"] is None:
            return f"{value['value']:.3f}"
        return f"{value['value']:.3f} [{value['lo']:.3f}, {value['hi']:.3f}]"
    if isinstance(value, Mapping) and "median" in value:
        med = "—" if value["median"] is None else f"{value['median']:g}"
        return f"{med} ({value['n_censored']}/{value['n']} censored)"
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, float):
        return f"{value:.3g}" if np.isfinite(value) else str(value)
    return str(value)


def markdown_table(
    rows: Sequence[Mapping[str, Any]], columns: Sequence[str]
) -> str:
    """GitHub markdown table of `columns` (missing values as —)."""
    if not rows:
        return "_none_\n"
    head = "| " + " | ".join(columns) + " |\n"
    sep = "|" + "---|" * len(columns) + "\n"
    body = "".join(
        "| "
        + " | ".join(fmt(r.get(c)).replace("|", "\\|") for c in columns)
        + " |\n"
        for r in rows
    )
    return head + sep + body
